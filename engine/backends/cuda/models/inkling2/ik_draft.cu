// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling-2-Mini DSpark speculative drafter on CUDA: weights, draft KV caches, target feature injection, 3-layer
// non-causal GQA backbone, and single-pass GPU RNN Markov head.
#include <algorithm>
#include <cstring>
#include <format>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>

#include "backends/cuda/kernels/inkling/ik_draft_ops.h"
#include "backends/cuda/kernels/inkling/ik_head.h"
#include "backends/cuda/kv/kv_pieces.h"
#include "backends/cuda/models/inkling2/ik_draft.h"
#include "backends/cuda/models/inkling2/ik_draft_plan.h"
#include "backends/cuda/models/inkling2/ik_forward.h"
#include "backends/cuda/models/inkling2/ik_shape_check.h"
#include "models/ref/ref_ops.h"

namespace tona::cuda {

namespace {

constexpr uint32_t kGgmlF32 = 0, kGgmlBF16 = 30;
static_assert(kIkShapeDraftTaps == static_cast<size_t>(kIkDraftTaps));
static_assert(IkDrafter::kDraftHd == kIkDraftHd);

const TensorInfo& need(const Gguf& g, std::string_view name) {
    const TensorInfo* t = g.find(std::string(name));
    if (!t) throw std::runtime_error("IkDrafter: missing tensor " + std::string(name));
    return *t;
}

const TensorInfo& need_shape(const Gguf& g, std::string_view name, std::initializer_list<uint64_t> dims) {
    const TensorInfo& t = need(g, name);
    if (t.dims.size() != dims.size() || !std::equal(dims.begin(), dims.end(), t.dims.begin()))
        throw std::runtime_error("IkDrafter: unexpected shape for " + std::string(name));
    return t;
}

const TensorInfo& need_typed(const Gguf& g, std::string_view name, uint32_t want_type,
                             std::initializer_list<uint64_t> dims) {
    const TensorInfo& t = need_shape(g, name, dims);
    if (t.type != want_type)
        throw std::runtime_error(std::format("IkDrafter: {} has ggml type {}, expected {}", name, t.type, want_type));
    return t;
}

int read_dspark_int(const Gguf& g, const char* key, int lo, int hi) {
    const uint64_t v = g.get_uint(key);
    if (v < static_cast<uint64_t>(lo) || v > static_cast<uint64_t>(hi))
        throw std::runtime_error(std::format("IkDrafter: {} out of range: {}", key, v));
    return static_cast<int>(v);
}

void check_dims(int n_layer, int ff, int nh, int nkv) {
    if (n_layer <= 0 || n_layer > 256 || ff <= 0 || nh <= 0 || nkv <= 0 || (nh % nkv) != 0)
        throw std::runtime_error("IkDrafter: invalid DSpark layer or head dimensions");
}

}  // namespace

IkDrafter::Mat IkDrafter::upload_mat(const TensorInfo& t) {
    Mat m;
    m.type = t.type;
    m.k = (int)t.dims[0], m.out_rows = (int)t.dims[1];
    m.row_bytes = type_row_bytes(t.type, m.k);
    m.buf.alloc(t.bytes);
    cuda_check(cudaMemcpy(m.buf.raw(), t.data, t.bytes, cudaMemcpyHostToDevice), "dspark upload mat");
    vram_bytes_ += t.bytes;
    return m;
}

DevBuf IkDrafter::upload_f32(const TensorInfo& t) {
    const std::vector<float> v = ref::dequant_all(t);
    DevBuf b(v.size() * sizeof(float));
    cuda_check(cudaMemcpy(b.raw(), v.data(), b.bytes(), cudaMemcpyHostToDevice), "dspark upload f32");
    vram_bytes_ += b.bytes();
    return b;
}

DevBuf IkDrafter::upload_raw(const TensorInfo& t) {
    DevBuf b(t.bytes);
    cuda_check(cudaMemcpy(b.raw(), t.data, t.bytes, cudaMemcpyHostToDevice), "dspark upload raw");
    vram_bytes_ += t.bytes;
    return b;
}

void IkDrafter::mv_preq(const Mat& m, const float* x, float* y, int nb, cudaStream_t st) {
    kern::MatvecArgs a{};
    a.w = m.buf.as<uint8_t>(), a.xq = xq_.as<int8_t>(), a.meta = xm_.as<kern::Q8Meta>(), a.xf = x, a.y = y;
    a.row_bytes = m.row_bytes, a.exp_bytes = m.row_bytes * m.out_rows;
    a.k = m.k, a.out_rows = m.out_rows, a.n_used = 1, a.nb = nb, a.x_div = 1;
    kern::launch_matvec(m.type, a, st);
}

void IkDrafter::mv(const Mat& m, const float* x, float* y, int nb, cudaStream_t st) {
    kern::launch_quantize_q8(x, xq_.as<int8_t>(), xm_.as<kern::Q8Meta>(), m.k, nb, st);
    mv_preq(m, x, y, nb, st);
}

IkDrafter::IkDrafter(const Gguf& g, const Inkling2LoopModel& target, int64_t max_ctx)
    : target_(target), max_ctx_(max_ctx) {
    if (g.get_string("general.architecture") != "dflash") throw std::runtime_error("IkDrafter: not a dflash GGUF");
    if (max_ctx_ <= 0) throw std::runtime_error("IkDrafter: max_ctx must be positive");
    const int n_layer = read_dspark_int(g, "dflash.block_count", 1, 256);
    const uint64_t embd_u64 = g.get_uint("dflash.embedding_length");
    ff_ = read_dspark_int(g, "dflash.feed_forward_length", 1, std::numeric_limits<int32_t>::max());
    nh_ = read_dspark_int(g, "dflash.attention.head_count", 1, std::numeric_limits<int32_t>::max() / kIkDraftHd);
    nkv_ = read_dspark_int(g, "dflash.attention.head_count_kv", 1, nh_);
    block_size_ = read_dspark_int(g, "dflash.block_size", 2, 8);
    eps_ = (float)g.get_float("dflash.attention.layer_norm_rms_epsilon");
    rope_base_ = (float)g.get_float("dflash.rope.freq_base");
    softcap_ = g.has("dflash.final_logit_softcapping") ? (float)g.get_float("dflash.final_logit_softcapping") : 30.0f;
    taps_ = g.get_int_array("dflash.target_layers");
    ik_check_target_layers(taps_, target.hp().n_visits(), static_cast<size_t>(kIkDraftTaps));
    if (target.hp().vocab_real == 0 ||
        target.hp().vocab_real > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))
        throw std::runtime_error("IkDrafter: invalid target vocab_real");
    vocab_real_ = static_cast<int>(target.hp().vocab_real);
    check_dims(n_layer, ff_, nh_, nkv_);
    if (embd_u64 != static_cast<uint64_t>(target.hp().d) ||
        g.get_uint("dflash.attention.key_length") != static_cast<uint64_t>(kIkDraftHd))
        throw std::runtime_error("IkDrafter: unsupported DSpark hyperparameters");
    d_ = static_cast<int>(target.hp().d);
    load_shared_weights(g);
    load_layers(g, n_layer);
    alloc_scratch();
}

void IkDrafter::load_shared_weights(const Gguf& g) {
    const TensorInfo& w1 = need(g, "markov_w1.weight");
    if (w1.dims.size() != 2 || w1.type != kGgmlBF16)
        throw std::runtime_error("IkDrafter: markov_w1.weight must be 2D BF16");
    if (w1.dims[0] == 0 || w1.dims[0] > 256 || (w1.dims[0] % 8) != 0)
        throw std::runtime_error("IkDrafter: unsupported markov rank");
    if (w1.dims[1] < (uint64_t)vocab_real_)
        throw std::runtime_error("IkDrafter: markov_w1.weight vocab smaller than target vocab_real");
    markov_rank_ = (int)w1.dims[0];
    const uint64_t ud = (uint64_t)d_, ur = (uint64_t)markov_rank_, mv = w1.dims[1];
    tok_norm_ = upload_f32(need_typed(g, "token_embd_norm.weight", kGgmlF32, {ud}));
    out_norm_ = upload_f32(need_typed(g, "output_norm.weight", kGgmlF32, {ud}));
    mask_embd_ = upload_f32(need_typed(g, "mask_embd.weight", kGgmlF32, {ud, (uint64_t)(block_size_ - 1)}));
    markov_ctx_mix_ = upload_f32(need_typed(g, "markov_ctx_mix.weight", kGgmlF32, {(uint64_t)kIkDraftTaps}));
    markov_ctx_norm_ = upload_f32(need_typed(g, "markov_ctx_norm.weight", kGgmlF32, {ud}));
    markov_w1_ = upload_raw(w1);
    markov_w2_ = upload_raw(need_typed(g, "markov_w2.weight", kGgmlBF16, {ur, mv}));
    markov_w2_b_ = upload_f32(need_typed(g, "markov_w2.bias", kGgmlF32, {mv}));
    joint_proj_ = upload_raw(need_typed(g, "joint_proj.weight", kGgmlBF16, {2 * ud + 2 * ur, 3 * ur}));
    joint_proj_b_ = upload_f32(need_typed(g, "joint_proj.bias", kGgmlF32, {3 * ur}));
}

void IkDrafter::load_layers(const Gguf& g, int n_layer) {
    const uint64_t swa_u64 =
        g.has("dflash.attention.sliding_window") ? g.get_uint("dflash.attention.sliding_window") : 0u;
    const int swa_val = ik_check_dspark_swa(swa_u64);
    const std::vector<bool> swa_pat = ik_dspark_swa_pattern(g.kv(), n_layer, swa_val);
    const bool any_swa = std::any_of(swa_pat.begin(), swa_pat.end(), [](bool v) { return v; });
    (void)ik_check_dspark_swa(swa_u64, any_swa);
    const uint64_t ud = (uint64_t)d_, qd = (uint64_t)nh_ * kIkDraftHd;
    const uint64_t kvd = (uint64_t)nkv_ * kIkDraftHd, uff = (uint64_t)ff_;
    const uint64_t uhd = (uint64_t)kIkDraftHd, utaps = (uint64_t)kIkDraftTaps;
    layers_.resize((size_t)n_layer);
    for (int l = 0; l < n_layer; ++l) {
        Layer& L = layers_[(size_t)l];
        auto n = [&](const char* s) { return std::format("blk.{}.{}", l, s); };
        L.q = upload_mat(need_shape(g, n("attn_q.weight"), {ud, qd}));
        L.k = upload_mat(need_shape(g, n("attn_k.weight"), {ud, kvd}));
        L.v = upload_mat(need_shape(g, n("attn_v.weight"), {ud, kvd}));
        L.o = upload_mat(need_shape(g, n("attn_output.weight"), {qd, ud}));
        L.k_ctx = upload_mat(need_shape(g, n("attn_k_ctx.weight"), {ud, kvd}));
        L.v_ctx = upload_mat(need_shape(g, n("attn_v_ctx.weight"), {ud, kvd}));
        L.gate = upload_mat(need_shape(g, n("ffn_gate.weight"), {ud, uff}));
        L.up = upload_mat(need_shape(g, n("ffn_up.weight"), {ud, uff}));
        L.down = upload_mat(need_shape(g, n("ffn_down.weight"), {uff, ud}));
        L.attn_norm = upload_f32(need_typed(g, n("attn_norm.weight"), kGgmlF32, {ud}));
        L.q_norm = upload_f32(need_typed(g, n("attn_q_norm.weight"), kGgmlF32, {uhd}));
        L.k_norm = upload_f32(need_typed(g, n("attn_k_norm.weight"), kGgmlF32, {uhd}));
        L.k_ctx_norm = upload_f32(need_typed(g, n("attn_k_ctx_norm.weight"), kGgmlF32, {uhd}));
        L.ffn_norm = upload_f32(need_typed(g, n("ffn_norm.weight"), kGgmlF32, {ud}));
        L.ctx_mix = upload_f32(need_typed(g, n("ctx_mix.weight"), kGgmlF32, {utaps}));
        L.ctx_norm = upload_f32(need_typed(g, n("ctx_norm.weight"), kGgmlF32, {ud}));
        L.swa = swa_pat[(size_t)l] ? swa_val : 0;
        L.ring = L.swa > 0 ? L.swa + kIkDsparkRingPad : 0;
        const int64_t rows = L.ring > 0 ? L.ring : max_ctx_;
        const size_t kvb = (size_t)rows * nkv_ * kIkDraftHd * sizeof(__half);
        L.kc.alloc(kvb), L.vc.alloc(kvb);
        cuda_check(cudaMemset(L.kc.raw(), 0, kvb), "dspark zero kc");
        cuda_check(cudaMemset(L.vc.raw(), 0, kvb), "dspark zero vc");
        vram_bytes_ += 2 * kvb;
    }
}

size_t IkDrafter::kv_bytes_held() const {
    size_t n = 0;
    for (const Layer& L : layers_)
        if (L.ring == 0) n += L.kc.bytes() + L.vc.bytes();
    return n;
}

void IkDrafter::resize_ctx(int64_t rows) {
    for (Layer& L : layers_) {
        if (L.ring > 0) continue;
        vram_bytes_ -= L.kc.bytes() + L.vc.bytes();
        const size_t kvb = (size_t)rows * nkv_ * kIkDraftHd * sizeof(__half);
        L.kc.alloc(kvb), L.vc.alloc(kvb);
        cuda_check(cudaMemset(L.kc.raw(), 0, kvb), "dspark zero kc");
        cuda_check(cudaMemset(L.vc.raw(), 0, kvb), "dspark zero vc");
        vram_bytes_ += 2 * kvb;
    }
    max_ctx_ = rows;
}

void IkDrafter::alloc_scratch() {
    const size_t max_k = (size_t)std::max({d_, nh_ * kIkDraftHd, ff_});
    f_rnn_.alloc((size_t)d_ * 4);
    cuda_check(cudaMemset(f_rnn_.raw(), 0, f_rnn_.bytes()), "dspark zero f_rnn");
    ctx_tmp_.alloc(8 * (size_t)d_ * 4);
    x_.alloc(8 * (size_t)d_ * 4), xn_.alloc(8 * (size_t)d_ * 4);
    q_.alloc(8 * (size_t)nh_ * kIkDraftHd * 4), k_.alloc(8 * (size_t)nkv_ * kIkDraftHd * 4);
    v_.alloc(8 * (size_t)nkv_ * kIkDraftHd * 4), attn_o_.alloc(8 * (size_t)nh_ * kIkDraftHd * 4);
    part_o_.alloc(8 * (size_t)nh_ * kIkDraftAttnSplits * kIkDraftHd * 4);
    part_m_.alloc(8 * (size_t)nh_ * kIkDraftAttnSplits * 4);
    part_s_.alloc(8 * (size_t)nh_ * kIkDraftAttnSplits * 4);
    g_.alloc(8 * (size_t)ff_ * 4), u_.alloc(8 * (size_t)ff_ * 4), act_.alloc(8 * (size_t)ff_ * 4);
    xq_.alloc(8 * max_k), xm_.alloc(8 * ((max_k + 31) / 32) * sizeof(kern::Q8Meta));
    hidden_.alloc(8 * (size_t)d_ * 4);
    base_logits_.alloc(7 * (size_t)vocab_real_ * 4);
    rnn_state_.alloc((size_t)markov_rank_ * 4);
    joint_in_.alloc((size_t)(2 * markov_rank_ + 2 * d_) * 4);
    joint_out_.alloc((size_t)(3 * markov_rank_) * 4);
    markov_vec_.alloc((size_t)markov_rank_ * 4);
    markov_parts_.alloc(kIkDraftMarkovBlocks * sizeof(IkMarkovPart));
    prev_tok_dev_.alloc(4), out_tok_dev_.alloc(8 * 4), out_prob_dev_.alloc(8 * 4);
    host_anchor_.alloc((size_t)d_ * 4), host_out_tok_.alloc(8 * 4), host_out_prob_.alloc(8 * 4);
}

// The state of a conversation that starts (f_rnn and the rings). The rows of the global layer are not touched: they
// belong to a region, and the other conversation may hold the rest of the cache; a row is written before it is read.
void IkDrafter::reset(cudaStream_t st) {
    f_rnn_.zero(st);
    for (Layer& L : layers_) {
        if (L.ring == 0) continue;
        L.kc.zero(st);
        L.vc.zero(st);
    }
    cuda_check(cudaStreamSynchronize(st), "dspark reset sync");
}

size_t IkDrafter::state_bytes() const {
    size_t n = f_rnn_.bytes();
    for (const Layer& L : layers_) {
        if (L.ring > 0) n += L.kc.bytes() + L.vc.bytes();
    }
    return n;
}

size_t IkDrafter::kv_row_bytes() const {
    const size_t row = (size_t)nkv_ * kIkDraftHd * sizeof(__half);
    size_t n = 0;
    for (const Layer& L : layers_) {
        if (L.ring == 0) n += 2 * row;
    }
    return n;
}

void IkDrafter::save(cudaStream_t st) {
    const size_t total = state_bytes();
    if (saved_.bytes() < total) saved_.alloc(total);
    size_t off = 0;
    auto cp = [&](const DevBuf& b) {
        cuda_check(cudaMemcpyAsync(saved_.as<uint8_t>() + off, b.raw(), b.bytes(), cudaMemcpyDeviceToDevice, st),
                   "dspark save");
        off += b.bytes();
    };
    cp(f_rnn_);
    for (const Layer& L : layers_) {
        if (L.ring > 0) cp(L.kc), cp(L.vc);
    }
    cuda_check(cudaStreamSynchronize(st), "dspark save sync");
}

void IkDrafter::restore(cudaStream_t st) {
    if (saved_.bytes() < state_bytes()) throw std::logic_error("IkDrafter: restore without saved state");
    size_t off = 0;
    auto cp = [&](DevBuf& b) {
        cuda_check(cudaMemcpyAsync(b.raw(), saved_.as<uint8_t>() + off, b.bytes(), cudaMemcpyDeviceToDevice, st),
                   "dspark restore");
        off += b.bytes();
    };
    cp(f_rnn_);
    for (Layer& L : layers_) {
        if (L.ring > 0) cp(L.kc), cp(L.vc);
    }
    cuda_check(cudaStreamSynchronize(st), "dspark restore sync");
}

void IkDrafter::export_saved(uint8_t* host, cudaStream_t st) const {
    const size_t total = state_bytes();
    if (total == 0) return;
    if (saved_.bytes() < total) throw std::logic_error("IkDrafter: export without saved state");
    cuda_check(cudaMemcpyAsync(host, saved_.raw(), total, cudaMemcpyDeviceToHost, st), "dspark export state");
    cuda_check(cudaStreamSynchronize(st), "dspark export state sync");
}

void IkDrafter::import_saved(const uint8_t* host, cudaStream_t st) {
    const size_t total = state_bytes();
    if (total == 0) return;
    if (saved_.bytes() < total) saved_.alloc(total);
    cuda_check(cudaMemcpyAsync(saved_.raw(), host, total, cudaMemcpyHostToDevice, st), "dspark import state");
    cuda_check(cudaStreamSynchronize(st), "dspark import state sync");
}

std::vector<KvPlane> IkDrafter::kv_planes() const {
    std::vector<KvPlane> v;
    const size_t row = (size_t)nkv_ * kIkDraftHd * sizeof(__half);
    for (const Layer& L : layers_) {
        if (L.ring != 0) continue;
        v.push_back({L.kc.as<uint8_t>() + (size_t)row0_ * row, nullptr, row, SIZE_MAX});
        v.push_back({L.vc.as<uint8_t>() + (size_t)row0_ * row, nullptr, row, SIZE_MAX});
    }
    return v;
}

void IkDrafter::inject(const float* feats_dev, int n_tok, int64_t pos_start, cudaStream_t st) {
    if (n_tok <= 0) return;
    if (!feats_dev) throw std::runtime_error("IkDrafter: null target feature buffer");
    // Update f_rnn from the last committed token (anchor context for the next draft block)
    const float* last_feat = feats_dev + (int64_t)(n_tok - 1) * kIkDraftTaps * d_;
    k_ik_dspark_ctx_mix<<<1, 256, 0, st>>>(last_feat, markov_ctx_mix_.as<float>(), markov_ctx_norm_.as<float>(),
                                           f_rnn_.as<float>(), d_, eps_);
    for (int off = 0; off < n_tok; off += 8) {
        const int c = std::min(8, n_tok - off);
        const float* fp = feats_dev + (int64_t)off * kIkDraftTaps * d_;
        for (Layer& L : layers_) {
            k_ik_dspark_ctx_mix<<<c, 256, 0, st>>>(fp, L.ctx_mix.as<float>(), L.ctx_norm.as<float>(),
                                                   ctx_tmp_.as<float>(), d_, eps_);
            kern::launch_quantize_q8(ctx_tmp_.as<float>(), xq_.as<int8_t>(), xm_.as<kern::Q8Meta>(), d_, c, st);
            mv_preq(L.k_ctx, ctx_tmp_.as<float>(), k_.as<float>(), c, st);
            mv_preq(L.v_ctx, ctx_tmp_.as<float>(), v_.as<float>(), c, st);
            k_ik_dspark_qk_rope<<<dim3(nkv_, c), kIkDraftHd, 0, st>>>(
                {k_.as<float>(), L.k_ctx_norm.as<float>(), kc_of(L), nkv_, L.ring, pos_start + off, rope_base_, eps_});
            k_ik_dspark_write_v<<<dim3(nkv_, c), kIkDraftHd, 0, st>>>(v_.as<float>(), vc_of(L), nkv_, pos_start + off,
                                                                      L.ring);
        }
    }
}

void IkDrafter::draft(const IkDraftReq& req, std::vector<int32_t>& out_tokens, std::vector<float>& out_probs,
                      cudaStream_t st) {
    const int nd = std::clamp(req.n_draft, 1, block_size_ - 1);
    const int nb = 1 + nd;
    const std::vector<float> emb = ref::dequant(*target_.tok_embd(), req.anchor_tok, (uint64_t)d_);
    std::memcpy(host_anchor_.as<void>(), emb.data(), (size_t)d_ * 4);
    cuda_check(cudaMemcpyAsync(x_.raw(), host_anchor_.as<void>(), (size_t)d_ * 4, cudaMemcpyHostToDevice, st),
               "dspark anchor");
    launch_ik_rmsnorm({x_.as<float>(), tok_norm_.as<float>(), x_.as<float>(), d_, 1, eps_}, st);
    cuda_check(
        cudaMemcpyAsync(x_.as<float>() + d_, mask_embd_.raw(), (size_t)nd * d_ * 4, cudaMemcpyDeviceToDevice, st),
        "dspark masks");

    for (Layer& L : layers_) {
        launch_ik_rmsnorm({x_.as<float>(), L.attn_norm.as<float>(), xn_.as<float>(), d_, nb, eps_}, st);
        kern::launch_quantize_q8(xn_.as<float>(), xq_.as<int8_t>(), xm_.as<kern::Q8Meta>(), d_, nb, st);
        mv_preq(L.q, xn_.as<float>(), q_.as<float>(), nb, st);
        mv_preq(L.k, xn_.as<float>(), k_.as<float>(), nb, st);
        mv_preq(L.v, xn_.as<float>(), v_.as<float>(), nb, st);
        k_ik_dspark_qk_rope<<<dim3(nh_, nb), kIkDraftHd, 0, st>>>(
            {q_.as<float>(), L.q_norm.as<float>(), nullptr, nh_, 0, req.pos, rope_base_, eps_});
        k_ik_dspark_qk_rope<<<dim3(nkv_, nb), kIkDraftHd, 0, st>>>(
            {k_.as<float>(), L.k_norm.as<float>(), nullptr, nkv_, 0, req.pos, rope_base_, eps_});
        const int64_t span = ik_dspark_swa_span(req.pos, L.swa);
        const int splits = span >= 256 ? kIkDraftAttnSplits : 1;
        const IkDraftAttnArgs aa{q_.as<float>(),
                                 k_.as<float>(),
                                 v_.as<float>(),
                                 kc_of(L),
                                 vc_of(L),
                                 part_o_.as<float>(),
                                 part_m_.as<float>(),
                                 part_s_.as<float>(),
                                 attn_o_.as<float>(),
                                 nh_,
                                 nkv_,
                                 nb,
                                 L.ring,
                                 L.swa,
                                 splits,
                                 req.pos};
        k_ik_dspark_attn_s1<<<dim3(nh_, nb, splits), kIkDraftHd, 0, st>>>(aa);
        if (splits > 1) k_ik_dspark_attn_s2<<<dim3(nh_, nb), kIkDraftHd, 0, st>>>(aa);
        mv(L.o, attn_o_.as<float>(), xn_.as<float>(), nb, st);
        k_ik_add<<<(unsigned)((nb * d_ + 255) / 256), 256, 0, st>>>(x_.as<float>(), xn_.as<float>(), (int64_t)nb * d_);

        launch_ik_rmsnorm({x_.as<float>(), L.ffn_norm.as<float>(), xn_.as<float>(), d_, nb, eps_}, st);
        kern::launch_quantize_q8(xn_.as<float>(), xq_.as<int8_t>(), xm_.as<kern::Q8Meta>(), d_, nb, st);
        mv_preq(L.gate, xn_.as<float>(), g_.as<float>(), nb, st);
        mv_preq(L.up, xn_.as<float>(), u_.as<float>(), nb, st);
        k_ik_dspark_swiglu<<<(unsigned)(((int64_t)nb * ff_ + 255) / 256), 256, 0, st>>>(
            g_.as<float>(), u_.as<float>(), act_.as<float>(), (int64_t)nb * ff_);
        mv(L.down, act_.as<float>(), xn_.as<float>(), nb, st);
        k_ik_add<<<(unsigned)((nb * d_ + 255) / 256), 256, 0, st>>>(x_.as<float>(), xn_.as<float>(), (int64_t)nb * d_);
    }

    // Final output norm on draft slots 1..nd, then target LM head (shared Q5_K in VRAM)
    launch_ik_rmsnorm({x_.as<float>() + d_, out_norm_.as<float>(), hidden_.as<float>(), d_, nd, eps_}, st);
    kern::launch_quantize_q8(hidden_.as<float>(), xq_.as<int8_t>(), xm_.as<kern::Q8Meta>(), d_, nd, st);
    kern::MatvecArgs ha{};
    ha.w = req.lm_head->as<uint8_t>(), ha.xq = xq_.as<int8_t>(), ha.meta = xm_.as<kern::Q8Meta>();
    ha.xf = hidden_.as<float>(), ha.y = base_logits_.as<float>();
    ha.row_bytes = type_row_bytes(req.lm_type, d_), ha.k = d_, ha.out_rows = vocab_real_;
    ha.n_used = 1, ha.nb = nd, ha.x_div = 1;
    kern::launch_matvec(req.lm_type, ha, st);
    run_markov_head(req.anchor_tok, nd, st);
    cuda_check(
        cudaMemcpyAsync(host_out_tok_.as<void>(), out_tok_dev_.raw(), (size_t)nd * 4, cudaMemcpyDeviceToHost, st),
        "dspark tok d2h");
    cuda_check(
        cudaMemcpyAsync(host_out_prob_.as<void>(), out_prob_dev_.raw(), (size_t)nd * 4, cudaMemcpyDeviceToHost, st),
        "dspark prob d2h");
    cuda_check(cudaStreamSynchronize(st), "dspark sync");
    out_tokens.assign(host_out_tok_.as<int32_t>(), host_out_tok_.as<int32_t>() + nd);
    out_probs.assign(host_out_prob_.as<float>(), host_out_prob_.as<float>() + nd);
}

void IkDrafter::run_markov_head(int32_t anchor_tok, int nd, cudaStream_t st) {
    // RNN Markov head: sequential over i = 0..nd-1 entirely on GPU (zero intermediate D2H syncs)
    rnn_state_.zero(st);
    *host_out_tok_.as<int32_t>() = anchor_tok;
    cuda_check(cudaMemcpyAsync(prev_tok_dev_.raw(), host_out_tok_.as<void>(), 4, cudaMemcpyHostToDevice, st),
               "dspark prev");
    const int joint_in_n = 2 * markov_rank_ + 2 * d_;
    for (int i = 0; i < nd; ++i) {
        k_ik_dspark_joint_cat<<<(unsigned)((joint_in_n + 255) / 256), 256, 0, st>>>(
            {rnn_state_.as<float>(), markov_w1_.as<__nv_bfloat16>(), prev_tok_dev_.as<int32_t>(),
             hidden_.as<float>() + (size_t)i * d_, f_rnn_.as<float>(), joint_in_.as<float>(), markov_rank_, d_});
        k_ik_dspark_joint_mv<<<3 * markov_rank_, 128, 0, st>>>(joint_proj_.as<__nv_bfloat16>(),
                                                               joint_proj_b_.as<float>(), joint_in_.as<float>(),
                                                               joint_out_.as<float>(), joint_in_n);
        k_ik_dspark_rnn_gate<<<1, 256, 0, st>>>(joint_out_.as<float>(), rnn_state_.as<float>(), markov_vec_.as<float>(),
                                                markov_rank_);
        IkMarkovPickArgs pa{base_logits_.as<float>() + (size_t)i * vocab_real_,
                            markov_w2_.as<__nv_bfloat16>(),
                            markov_w2_b_.as<float>(),
                            markov_vec_.as<float>(),
                            markov_parts_.as<IkMarkovPart>(),
                            out_tok_dev_.as<int32_t>() + i,
                            out_prob_dev_.as<float>() + i,
                            prev_tok_dev_.as<int32_t>(),
                            vocab_real_,
                            markov_rank_,
                            softcap_};
        k_ik_dspark_markov_s1<<<kIkDraftMarkovBlocks, 256, 0, st>>>(pa);
        k_ik_dspark_markov_s2<<<1, 256, 0, st>>>(pa);
    }
}

std::vector<KvPlane> ik_kv_planes(const IkForward& fw, const IkDrafter* dr) {
    std::vector<KvPlane> v = fw.kv_planes();
    if (dr) {
        const std::vector<KvPlane> d = dr->kv_planes();
        v.insert(v.end(), d.begin(), d.end());
    }
    return v;
}

void ik_export_saved(const IkForward& fw, const IkDrafter* dr, uint8_t* host, cudaStream_t st) {
    fw.export_saved(host);
    if (dr) dr->export_saved(host + fw.state_bytes(), st);
}

void ik_import_saved(IkForward& fw, IkDrafter* dr, const uint8_t* host, cudaStream_t st) {
    fw.import_saved(host);
    if (dr) dr->import_saved(host + fw.state_bytes(), st);
}

}  // namespace tona::cuda
