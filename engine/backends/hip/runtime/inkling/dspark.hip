// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling-2-Mini DSpark 3-layer drafter loader, context injection, and block drafting on HIP.
#include <algorithm>
#include <cstring>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/kernels/gemm/gemm.h"
#include "backends/hip/kernels/matvec/matvec.h"
#include "backends/hip/platform/graph_raii.h"
#include "backends/hip/runtime/inkling/dspark.h"
#include "backends/hip/runtime/inkling/forward.h"
#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/shape_check.h"
#include "base/env.h"
#include "gguf/quant.h"
#include "models/binder.h"
#include "models/inkling/vram_geometry.h"

namespace tona::gpu::inkling {

namespace {

int64_t read_dspark_u32(const Gguf& g, const char* key) {
    const uint64_t v = g.get_uint(key);
    if (v > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw std::runtime_error(std::format("DSpark: {} = {} out of range", key, v));
    return static_cast<int64_t>(v);
}

const TensorInfo* check_mat_type(const TensorInfo* t, bool (*type_ok)(uint32_t), const char* kind) {
    if (!type_ok(t->type))
        throw std::runtime_error(std::format("DSpark: unsupported {} quant type {} for {}", kind, t->type, t->name));
    return t;
}

}  // namespace

void* DSpark::alloc_dev(size_t bytes) {
    void* p = arena_.alloc(bytes, arena_block_bytes());
    HIPCHECK(hipMemset(p, 0, bytes));
    vram_ += bytes;
    return p;
}

DevMat DSpark::upload_mat(const TensorInfo* t) {
    void* p = alloc_dev(t->bytes);
    HIPCHECK(hipMemcpy(p, t->data, t->bytes, hipMemcpyHostToDevice));
    return {p, t->type, (int64_t)t->dims[0], (int64_t)t->dims[1]};
}

const float* DSpark::upload_f32(const TensorInfo* t) {
    std::vector<float> v(t->elements());
    dequantize_row(t->type, t->data, v.data(), (int64_t)v.size());
    float* p = static_cast<float*>(alloc_dev(v.size() * sizeof(float)));
    HIPCHECK(hipMemcpy(p, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice));
    return p;
}

namespace {

struct DsparkBytesShape {
    int64_t weights, n_head_kv, key_length, window;
};

DsparkBytesShape dspark_shape(const Gguf& g) {
    size_t w = 0;
    for (const TensorInfo& t : g.tensors()) w += t.bytes;
    return {(int64_t)w, read_dspark_u32(g, "dflash.attention.head_count_kv"),
            read_dspark_u32(g, "dflash.attention.key_length"), read_dspark_u32(g, "dflash.attention.sliding_window")};
}

}  // namespace

size_t DSpark::fixed_bytes(const Gguf& g) {
    const DsparkBytesShape s = dspark_shape(g);
    return (size_t)tona::inkling::dspark_fixed_bytes(s.weights, s.n_head_kv, s.key_length, s.window, kMaxBlock);
}

int64_t DSpark::kv_bytes_per_position(const Gguf& g) {
    const DsparkBytesShape s = dspark_shape(g);
    return tona::inkling::dspark_bytes_per_position(s.n_head_kv, s.key_length);
}

size_t DSpark::estimate_bytes(const Gguf& g, int64_t max_ctx) {
    return fixed_bytes(g) + (size_t)(max_ctx * kv_bytes_per_position(g));
}

void DSpark::load_weights(const Gguf& g) {
    Binder b(g, "DSpark");
    const uint64_t D = (uint64_t)d_, QD = (uint64_t)(nh_ * hd_), KVD = (uint64_t)(nkv_ * hd_), FF = (uint64_t)ff_;
    tok_norm_ = upload_f32(b.need("token_embd_norm.weight", {D}));
    out_norm_ = upload_f32(b.need("output_norm.weight", {D}));
    mask_embd_ = upload_f32(b.need("mask_embd.weight", {D, (uint64_t)(kMaxBlock - 1)}));
    markov_ctx_mix_ = upload_f32(b.need("markov_ctx_mix.weight", {kTargets}));
    markov_ctx_norm_ = upload_f32(b.need("markov_ctx_norm.weight", {D}));
    const TensorInfo* w1_meta = g.find("markov_w1.weight");
    if (!w1_meta || w1_meta->dims.size() != 2) throw std::runtime_error("DSpark: missing markov_w1.weight");
    rank_ = (int64_t)w1_meta->dims[0];
    const TensorInfo* w1 = b.need("markov_w1.weight", {(uint64_t)rank_, w1_meta->dims[1]});
    markov_w1_ = upload_mat(w1);
    auto up_head = [&](const std::string& name, const std::vector<uint64_t>& dims) {
        return upload_mat(check_mat_type(b.need(name, dims), dspark_float_matvec_type_ok, "Markov head"));
    };
    auto up_layer = [&](const std::string& name, const std::vector<uint64_t>& dims) {
        return upload_mat(check_mat_type(b.need(name, dims), dspark_layer_mat_type_ok, "layer"));
    };
    markov_w2_ = up_head("markov_w2.weight", {(uint64_t)rank_, w1->dims[1]});
    w2_bias_ = upload_f32(b.need("markov_w2.bias", {w1->dims[1]}));
    joint_proj_ = up_head("joint_proj.weight", {(uint64_t)(2 * d_ + 2 * rank_), (uint64_t)(3 * rank_)});
    joint_bias_ = upload_f32(b.need("joint_proj.bias", {(uint64_t)(3 * rank_)}));
    for (int l = 0; l < kLayers; l++) {
        Layer& L = layers_[l];
        const std::string p = "blk." + std::to_string(l) + ".";
        L.attn_norm = upload_f32(b.need(p + "attn_norm.weight", {D}));
        L.q_norm = upload_f32(b.need(p + "attn_q_norm.weight", {(uint64_t)hd_}));
        L.k_norm = upload_f32(b.need(p + "attn_k_norm.weight", {(uint64_t)hd_}));
        L.k_ctx_norm = upload_f32(b.need(p + "attn_k_ctx_norm.weight", {(uint64_t)hd_}));
        L.ffn_norm = upload_f32(b.need(p + "ffn_norm.weight", {D}));
        L.ctx_mix = upload_f32(b.need(p + "ctx_mix.weight", {kTargets}));
        L.ctx_norm = upload_f32(b.need(p + "ctx_norm.weight", {D}));
        L.q = up_layer(p + "attn_q.weight", {D, QD});
        L.k = up_layer(p + "attn_k.weight", {D, KVD});
        L.v = up_layer(p + "attn_v.weight", {D, KVD});
        L.o = up_layer(p + "attn_output.weight", {QD, D});
        L.k_ctx = up_layer(p + "attn_k_ctx.weight", {D, KVD});
        L.v_ctx = up_layer(p + "attn_v_ctx.weight", {D, KVD});
        L.gate = up_layer(p + "ffn_gate.weight", {D, FF});
        L.up = up_layer(p + "ffn_up.weight", {D, FF});
        L.down = up_layer(p + "ffn_down.weight", {FF, D});
        L.is_swa = (l != 1);
        L.ring = L.is_swa ? swa_ + kMaxBlock : 0;
        const size_t cells = L.is_swa ? (size_t)L.ring : (size_t)max_ctx_;
        L.K_cache = static_cast<_Float16*>(alloc_dev(cells * KVD * sizeof(_Float16)));
        L.V_cache = static_cast<_Float16*>(alloc_dev(cells * KVD * sizeof(_Float16)));
    }
    b.expect_all_used();
}

void DSpark::alloc_scratch(size_t v_alloc, int chunk) {
    const size_t C = (size_t)chunk, D = (size_t)d_, QD = (size_t)(nh_ * hd_);
    const size_t KVD = (size_t)(nkv_ * hd_), FF = (size_t)ff_;
    ctx_tmp_ = static_cast<float*>(alloc_dev(C * D * sizeof(float)));
    kv_tmp_ = static_cast<float*>(alloc_dev(C * KVD * sizeof(float)));
    f_rnn_ = static_cast<float*>(alloc_dev(D * sizeof(float)));
    x_ = static_cast<float*>(alloc_dev(kMaxBlock * D * sizeof(float)));
    xn_ = static_cast<float*>(alloc_dev(kMaxBlock * D * sizeof(float)));
    q_ = static_cast<float*>(alloc_dev(kMaxBlock * QD * sizeof(float)));
    k_ = static_cast<float*>(alloc_dev(kMaxBlock * KVD * sizeof(float)));
    v_ = static_cast<float*>(alloc_dev(kMaxBlock * KVD * sizeof(float)));
    o_ = static_cast<float*>(alloc_dev(kMaxBlock * QD * sizeof(float)));
    g_ = static_cast<float*>(alloc_dev(kMaxBlock * FF * sizeof(float)));
    u_ = static_cast<float*>(alloc_dev(kMaxBlock * FF * sizeof(float)));
    h_out_ = static_cast<float*>(alloc_dev(kMaxBlock * D * sizeof(float)));
    base_lg_ = static_cast<float*>(alloc_dev(kMaxBlock * v_alloc * sizeof(float)));
    m_lg_ = static_cast<float*>(alloc_dev(v_alloc * sizeof(float)));
    state_ = static_cast<float*>(alloc_dev((size_t)rank_ * sizeof(float)));
    joint_in_ = static_cast<float*>(alloc_dev((size_t)(2 * rank_ + 2 * d_) * sizeof(float)));
    joint_out_ = static_cast<float*>(alloc_dev((size_t)(3 * rank_) * sizeof(float)));
    markov_ = static_cast<float*>(alloc_dev((size_t)rank_ * sizeof(float)));
    blk_max_ = static_cast<float*>(alloc_dev(256 * sizeof(float)));
    blk_sum_ = static_cast<float*>(alloc_dev(256 * sizeof(float)));
    attn_scratch_ = static_cast<float*>(
        alloc_dev((size_t)kMaxBlock * (size_t)nh_ * kDsparkSplits * (size_t)(hd_ + 2) * sizeof(float)));
    blk_idx_ = static_cast<int32_t*>(alloc_dev(256 * sizeof(int32_t)));
    prev_dev_ = static_cast<int32_t*>(alloc_dev(sizeof(int32_t)));
    pos_dev_ = static_cast<int64_t*>(alloc_dev(sizeof(int64_t)));
    out_tok_dev_ = static_cast<int32_t*>(alloc_dev(kMaxBlock * sizeof(int32_t)));
    out_prob_dev_ = static_cast<float*>(alloc_dev(kMaxBlock * sizeof(float)));
    HIPCHECK(hipHostMalloc(reinterpret_cast<void**>(&out_tok_pin_), kMaxBlock * sizeof(int32_t)));
    HIPCHECK(hipHostMalloc(reinterpret_cast<void**>(&out_prob_pin_), kMaxBlock * sizeof(float)));
    const DsparkScratchLayout sc = dspark_scratch_layout(D, QD, FF, C, (size_t)kMaxBlock);
    xh_ = static_cast<_Float16*>(alloc_dev(sc.xh_elems * sizeof(_Float16)));
    xq_ = static_cast<int8_t*>(alloc_dev(sc.xq_bytes));
    xm_ = static_cast<tona::gpu::Q8Meta*>(alloc_dev(sc.xm_count * sizeof(tona::gpu::Q8Meta)));
}

DSpark::DSpark(const Gguf& g, const DsparkCfg& cfg)
    : vocab_(cfg.vocab_real), max_ctx_(cfg.max_ctx), graph_on_(env::integer("TONA_INKLING_GRAPH", 1) != 0) {
    try {
        d_ = read_dspark_u32(g, "dflash.embedding_length");
        ff_ = read_dspark_u32(g, "dflash.feed_forward_length");
        nh_ = read_dspark_u32(g, "dflash.attention.head_count");
        nkv_ = read_dspark_u32(g, "dflash.attention.head_count_kv");
        hd_ = read_dspark_u32(g, "dflash.attention.key_length");
        swa_ = read_dspark_u32(g, "dflash.attention.sliding_window");
        eps_ = (float)g.get_float("dflash.attention.layer_norm_rms_epsilon");
        rope_base_ = (float)g.get_float("dflash.rope.freq_base");
        softcap_ =
            g.has("dflash.final_logit_softcapping") ? (float)g.get_float("dflash.final_logit_softcapping") : 30.0f;
        target_layers_ = g.get_int_array("dflash.target_layers");
        const TensorInfo* w1_meta = g.find("markov_w1.weight");
        if (!w1_meta || w1_meta->dims.size() != 2 ||
            w1_meta->dims[0] > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
            w1_meta->dims[1] > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
            throw std::runtime_error("DSpark: missing or invalid markov_w1.weight");
        check_dspark_shapes({read_dspark_u32(g, "dflash.block_count"), (int64_t)target_layers_.size(), d_, cfg.target_d,
                             ff_, nh_, nkv_, hd_, swa_, (int64_t)w1_meta->dims[0], (int64_t)w1_meta->dims[1],
                             w1_meta->type, cfg.vocab_real});
        dspark_check_target_layers(target_layers_, cfg.target_n_visits);
        load_weights(g);
        alloc_scratch(std::max((size_t)markov_w1_.rows, (size_t)cfg.vocab_pad), cfg.chunk);
    } catch (...) {
        release();
        throw;
    }
}

DSpark::~DSpark() { release(); }

void DSpark::release() noexcept {
    for (auto*& e : draft_exec_) {
        if (e) (void)hipGraphExecDestroy(e);
        e = nullptr;
    }
    if (cap_) (void)hipStreamDestroy(cap_), cap_ = nullptr;
    if (out_tok_pin_) (void)hipHostFree(out_tok_pin_), out_tok_pin_ = nullptr;
    if (out_prob_pin_) (void)hipHostFree(out_prob_pin_), out_prob_pin_ = nullptr;
    arena_.release();
}

void DSpark::reset_state(hipStream_t st) {
    // f_rnn_ and SWA KV rings are exported in full by export_state(); zero them so prior sequences cannot leak.
    if (f_rnn_) HIPCHECK(hipMemsetAsync(f_rnn_, 0, (size_t)d_ * sizeof(float), st));
    const size_t kvd = (size_t)(nkv_ * hd_) * sizeof(_Float16);
    for (int l = 0; l < kLayers; l++) {
        if (!layers_[l].is_swa) continue;
        const size_t rb = (size_t)layers_[l].ring * kvd;
        if (layers_[l].K_cache) HIPCHECK(hipMemsetAsync(layers_[l].K_cache, 0, rb, st));
        if (layers_[l].V_cache) HIPCHECK(hipMemsetAsync(layers_[l].V_cache, 0, rb, st));
    }
}

size_t DSpark::state_bytes() const {
    const size_t kvd = (size_t)(nkv_ * hd_) * sizeof(_Float16);
    size_t bytes = (size_t)d_ * sizeof(float);  // f_rnn_
    for (int l = 0; l < kLayers; l++)
        if (layers_[l].is_swa) bytes += 2 * (size_t)layers_[l].ring * kvd;
    return bytes;
}

size_t DSpark::kv_row_bytes() const {
    const size_t kvd = (size_t)(nkv_ * hd_) * sizeof(_Float16);
    size_t bytes = 0;
    for (int l = 0; l < kLayers; l++)
        if (!layers_[l].is_swa) bytes += 2 * kvd;
    return bytes;
}

void DSpark::export_state(uint8_t* host, hipStream_t st) const {
    const size_t fb = (size_t)d_ * sizeof(float);
    const size_t kvd = (size_t)(nkv_ * hd_) * sizeof(_Float16);
    HIPCHECK(hipMemcpyAsync(host, f_rnn_, fb, hipMemcpyDeviceToHost, st));
    host += fb;
    for (int l = 0; l < kLayers; l++) {
        if (!layers_[l].is_swa) continue;
        const size_t rb = (size_t)layers_[l].ring * kvd;
        HIPCHECK(hipMemcpyAsync(host, layers_[l].K_cache, rb, hipMemcpyDeviceToHost, st));
        host += rb;
        HIPCHECK(hipMemcpyAsync(host, layers_[l].V_cache, rb, hipMemcpyDeviceToHost, st));
        host += rb;
    }
}

void DSpark::import_state(const uint8_t* host, hipStream_t st) {
    const size_t fb = (size_t)d_ * sizeof(float);
    const size_t kvd = (size_t)(nkv_ * hd_) * sizeof(_Float16);
    HIPCHECK(hipMemcpyAsync(f_rnn_, host, fb, hipMemcpyHostToDevice, st));
    host += fb;
    for (int l = 0; l < kLayers; l++) {
        if (!layers_[l].is_swa) continue;
        const size_t rb = (size_t)layers_[l].ring * kvd;
        HIPCHECK(hipMemcpyAsync(layers_[l].K_cache, host, rb, hipMemcpyHostToDevice, st));
        host += rb;
        HIPCHECK(hipMemcpyAsync(layers_[l].V_cache, host, rb, hipMemcpyHostToDevice, st));
        host += rb;
    }
}

void DSpark::export_kv(uint8_t* host, int64_t n_pos, hipStream_t st) const {
    if (n_pos <= 0) return;
    const size_t nb = (size_t)n_pos * (size_t)(nkv_ * hd_) * sizeof(_Float16);
    for (int l = 0; l < kLayers; l++) {
        if (layers_[l].is_swa) continue;
        HIPCHECK(hipMemcpyAsync(host, layers_[l].K_cache, nb, hipMemcpyDeviceToHost, st));
        host += nb;
        HIPCHECK(hipMemcpyAsync(host, layers_[l].V_cache, nb, hipMemcpyDeviceToHost, st));
        host += nb;
    }
}

void DSpark::kv_planes(std::vector<std::pair<const uint8_t*, size_t>>& out) const {
    const size_t row = (size_t)(nkv_ * hd_) * sizeof(_Float16);
    for (int l = 0; l < kLayers; l++) {
        if (layers_[l].is_swa) continue;
        out.emplace_back(reinterpret_cast<const uint8_t*>(layers_[l].K_cache), row);
        out.emplace_back(reinterpret_cast<const uint8_t*>(layers_[l].V_cache), row);
    }
}

void DSpark::import_kv(const uint8_t* host, int64_t n_pos, hipStream_t st) {
    if (n_pos <= 0) return;
    const size_t nb = (size_t)n_pos * (size_t)(nkv_ * hd_) * sizeof(_Float16);
    for (int l = 0; l < kLayers; l++) {
        if (layers_[l].is_swa) continue;
        HIPCHECK(hipMemcpyAsync(layers_[l].K_cache, host, nb, hipMemcpyHostToDevice, st));
        host += nb;
        HIPCHECK(hipMemcpyAsync(layers_[l].V_cache, host, nb, hipMemcpyHostToDevice, st));
        host += nb;
    }
}

void DSpark::mm_q(const DevMat& m, const float* x, float* y, int rows, hipStream_t st, bool pre_quant) {
    if (rows <= kMaxBlock && quantize_q8_len_supported(m.in) && matvec_q8_batch_supported(m.type)) {
        if (!pre_quant) quantize_q8(x, (int64_t)rows * m.in, {xq_, xm_}, st);
        matvec_q8_batch({m.type, m.in, m.rows, m.w, xq_, xm_, y, rows}, st);
        return;
    }
    if (!pre_quant) to_f16(x, xh_, rows * (int)m.in, st);
    const GemmQSeg seg{xh_,
                       static_cast<const uint8_t*>(m.w),
                       y,
                       rows,
                       (int32_t)m.rows,
                       (int32_t)m.in,
                       (int32_t)m.in,
                       (int32_t)m.rows,
                       type_row_bytes(m.type, m.in)};
    gemm_q(m.type, &seg, 1, st);
}

void DSpark::inject(const float* feats_dev, int n, int feat_stride, int64_t pos0, hipStream_t st) {
    if (n <= 0) return;
    const int kvd = (int)(nkv_ * hd_);
    // Only the last injected token feeds f_rnn_ for the next draft block
    dspark_ctx_mix(
        {feats_dev + (size_t)(n - 1) * d_, markov_ctx_mix_, markov_ctx_norm_, f_rnn_, 1, feat_stride, (int)d_, eps_},
        st);
    for (int l = 0; l < kLayers; l++) {
        Layer& L = layers_[l];
        const DsparkInjectWindow w = dspark_inject_window(n, pos0, L.ring);
        dspark_ctx_mix(
            {feats_dev + (size_t)w.off * d_, L.ctx_mix, L.ctx_norm, ctx_tmp_, w.count, feat_stride, (int)d_, eps_}, st);
        mm_q(L.k_ctx, ctx_tmp_, kv_tmp_, w.count, st, false);
        dspark_head_norm_rope(
            {kv_tmp_, L.k_ctx_norm, L.K_cache, w.count, (int)nkv_, (int)hd_, w.pos, L.ring, eps_, rope_base_}, st);
        const bool same_path = (w.count > kMaxBlock) ||
                               (matvec_q8_batch_supported(L.k_ctx.type) == matvec_q8_batch_supported(L.v_ctx.type));
        mm_q(L.v_ctx, ctx_tmp_, kv_tmp_, w.count, st, same_path);
        dspark_kv_write_f16({kv_tmp_, L.V_cache, w.count, kvd, w.pos, L.ring}, st);
    }
}

void DSpark::run_layer(int l, int nb, int64_t pos, const int64_t* pos_dev, hipStream_t st) {
    Layer& L = layers_[l];
    rms_rows({x_, L.attn_norm, xn_, nb, (int)d_, eps_}, st);
    const bool qkv_q8 = nb <= kMaxBlock && quantize_q8_len_supported(d_) && matvec_q8_batch_supported(L.q.type) &&
                        matvec_q8_batch_supported(L.k.type) && matvec_q8_batch_supported(L.v.type);
    if (qkv_q8) quantize_q8(xn_, (int64_t)nb * d_, {xq_, xm_}, st);
    mm_q(L.q, xn_, q_, nb, st, qkv_q8);
    mm_q(L.k, xn_, k_, nb, st, qkv_q8);
    mm_q(L.v, xn_, v_, nb, st, qkv_q8);
    dspark_head_norm_rope({q_, L.q_norm, nullptr, nb, (int)nh_, (int)hd_, pos, 0, eps_, rope_base_, pos_dev}, st);
    dspark_head_norm_rope({k_, L.k_norm, nullptr, nb, (int)nkv_, (int)hd_, pos, 0, eps_, rope_base_, pos_dev}, st);
    dspark_attend({q_, k_, v_, L.K_cache, L.V_cache, o_, (int)nh_, (int)nkv_, (int)hd_, nb, pos, L.is_swa ? swa_ : 0,
                   L.ring, pos_dev, attn_scratch_},
                  st);
    mm_q(L.o, o_, xn_, nb, st);
    dspark_add_inplace(x_, xn_, (int64_t)nb * d_, st);
    rms_rows({x_, L.ffn_norm, xn_, nb, (int)d_, eps_}, st);
    const bool gu_q8 = nb <= kMaxBlock && quantize_q8_len_supported(d_) && matvec_q8_batch_supported(L.gate.type) &&
                       matvec_q8_batch_supported(L.up.type);
    if (gu_q8) quantize_q8(xn_, (int64_t)nb * d_, {xq_, xm_}, st);
    mm_q(L.gate, xn_, g_, nb, st, gu_q8);
    mm_q(L.up, xn_, u_, nb, st, gu_q8);
    dspark_swiglu_inplace(g_, u_, (int64_t)nb * ff_, st);
    mm_q(L.down, g_, xn_, nb, st);
    dspark_add_inplace(x_, xn_, (int64_t)nb * d_, st);
}

void DSpark::draft_body(const DsparkDraftReq& req, const int64_t* pos_dev, hipStream_t st) {
    const int n_draft = req.nb - 1;
    dspark_build_inputs({req.anchor_emb_dev, tok_norm_, mask_embd_, x_, req.nb, (int)d_, eps_}, st);
    for (int l = 0; l < kLayers; l++) run_layer(l, req.nb, req.pos, pos_dev, st);
    rms_rows({x_ + d_, out_norm_, h_out_, n_draft, (int)d_, eps_}, st);
    mm_q(*req.lm_head, h_out_, base_lg_, n_draft, st);
    const int64_t v_pad = req.lm_head->rows;
    HIPCHECK(hipMemsetAsync(state_, 0, (size_t)rank_ * sizeof(float), st));
    for (int i = 0; i < n_draft; i++) {
        const int32_t* prev_ptr = i == 0 ? prev_dev_ : out_tok_dev_ + (i - 1);
        dspark_markov_in({state_, h_out_ + (int64_t)i * d_, f_rnn_, static_cast<const uint16_t*>(markov_w1_.w),
                          prev_ptr, joint_in_, (int)rank_, (int)d_},
                         st);
        matvec({joint_proj_.type, joint_proj_.in, joint_proj_.rows, joint_proj_.w, joint_in_, joint_out_}, st);
        dspark_gru_update({joint_out_, joint_bias_, state_, markov_, (int)rank_}, st);
        matvec({markov_w2_.type, markov_w2_.in, markov_w2_.rows, markov_w2_.w, markov_, m_lg_}, st);
        dspark_pick_token({base_lg_ + (int64_t)i * v_pad, m_lg_, w2_bias_, blk_max_, blk_sum_, blk_idx_,
                           out_tok_dev_ + i, out_prob_dev_ + i, (int)vocab_, softcap_},
                          st);
    }
}

void DSpark::capture_draft(const DsparkDraftReq& req) {
    if (!cap_) HIPCHECK(hipStreamCreateWithFlags(&cap_, hipStreamNonBlocking));
    if (draft_exec_[req.nb]) {
        (void)hipGraphExecDestroy(draft_exec_[req.nb]);
        draft_exec_[req.nb] = nullptr;
    }
    HipGraphHandle g;
    {
        HipStreamCaptureGuard cap_guard(cap_, hipStreamCaptureModeThreadLocal);
        draft_body(req, pos_dev_, cap_);
        cap_guard.end(g);
    }
    HIPCHECK(hipGraphInstantiateWithFlags(&draft_exec_[req.nb], g.get(), 0));
    draft_lm_w_[req.nb] = req.lm_head->w;
    draft_anc_[req.nb] = req.anchor_emb_dev;
}

void DSpark::replay_draft(const DsparkDraftReq& req, hipStream_t st) {
    HIPCHECK(hipMemcpyAsync(pos_dev_, &req.pos, sizeof(int64_t), hipMemcpyHostToDevice, st));
    if (!draft_exec_[req.nb] || draft_lm_w_[req.nb] != req.lm_head->w || draft_anc_[req.nb] != req.anchor_emb_dev)
        capture_draft(req);
    HIPCHECK(hipGraphLaunch(draft_exec_[req.nb], st));
}

void DSpark::draft(const DsparkDraftReq& req, std::vector<int32_t>& out_tokens, std::vector<float>& out_probs,
                   hipStream_t st) {
    const int n_draft = req.nb - 1;
    out_tokens.resize(n_draft);
    out_probs.resize(n_draft);
    if (n_draft <= 0) return;
    HIPCHECK(hipMemcpyAsync(prev_dev_, &req.last_tok, sizeof(int32_t), hipMemcpyHostToDevice, st));
    if (graph_on_ && req.nb <= kMaxBlock && draft_warm_[req.nb]) {
        replay_draft(req, st);
    } else {
        draft_body(req, nullptr, st);
        if (req.nb <= kMaxBlock) draft_warm_[req.nb] = true;
    }
    HIPCHECK(hipMemcpyAsync(out_tok_pin_, out_tok_dev_, (size_t)n_draft * sizeof(int32_t), hipMemcpyDeviceToHost, st));
    HIPCHECK(hipMemcpyAsync(out_prob_pin_, out_prob_dev_, (size_t)n_draft * sizeof(float), hipMemcpyDeviceToHost, st));
    HIPCHECK(hipStreamSynchronize(st));
    std::memcpy(out_tokens.data(), out_tok_pin_, (size_t)n_draft * sizeof(int32_t));
    std::memcpy(out_probs.data(), out_prob_pin_, (size_t)n_draft * sizeof(float));
}

}  // namespace tona::gpu::inkling
