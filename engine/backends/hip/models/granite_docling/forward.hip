// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/kernels/gemm/gemm.h"
#include "backends/hip/models/granite_docling/forward.h"
#include "backends/hip/models/granite_docling/kernels.h"
#include "backends/hip/models/granite_docling/vision_hip.h"
#include "backends/hip/platform/graph_raii.h"
#include "backends/hip/platform/hip_device.h"
#include "base/env.h"
#include "core/memory/budget.h"
#include "core/memory/priority.h"
#include "models/ref/ref_ops.h"

namespace tona::gpu::granite_docling {

namespace {

bool device_supports_fp8() {
#ifdef TONA_HIP_RDNA3
    return false;
#else
    int dev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
    return std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
#endif
}

void* alloc_dev(size_t bytes, size_t& total) {
    void* p = nullptr;
    HIPCHECK(hipMalloc(&p, std::max<size_t>(bytes, 16)));
    total += bytes;
    return p;
}

WeightView upload_w(const TensorInfo& t, uint8_t* arena, size_t& off, hipStream_t st) {
    uint8_t* dst = arena + off;
    HIPCHECK(hipMemcpyAsync(dst, t.data, t.bytes, hipMemcpyHostToDevice, st));
    off += gd_padded_tensor_bytes(t, kMatvecReadPad);
    const int64_t in = (int64_t)t.dims[0], out = (int64_t)t.dims[1];
    return {dst, t.type, in, out, (int64_t)(t.bytes / (size_t)out)};
}

const float* upload_f32(const TensorInfo& t, uint8_t* arena, size_t& off, hipStream_t st) {
    float* dst = reinterpret_cast<float*>(arena + off);
    if (t.type == 0) {
        HIPCHECK(hipMemcpyAsync(dst, t.data, t.bytes, hipMemcpyHostToDevice, st));
    } else {
        const std::vector<float> tmp = ref::dequant(t, 0, t.dims[0]);
        HIPCHECK(hipMemcpyAsync(dst, tmp.data(), tmp.size() * sizeof(float), hipMemcpyHostToDevice, st));
        HIPCHECK(hipStreamSynchronize(st));
    }
    off += gd_align_up((size_t)t.dims[0] * sizeof(float) + kMatvecReadPad);
    return dst;
}

}  // namespace

Forward::Forward(const GraniteDoclingModel& m, int64_t max_ctx)
    : m_(m), h_(m.hp()), sc_(gd_scaling_params(h_)), max_ctx_(max_ctx) {
    HIPCHECK(hipStreamCreate(&st_));
    fp8_on_ = device_supports_fp8() && env::integer("TONA_GD_FP8", 1) != 0 && (h_.d % 64 == 0) && (h_.d_ff % 64 == 0) &&
              (h_.d <= 8192) && (h_.d_ff <= 8192);
    fp8_out_ = fp8_on_ && env::integer("TONA_GD_FP8_OUT", 1) != 0;
    graph_on_ = env::integer("TONA_GD_GRAPH", 1) != 0 && (h_.d % 32 == 0) && (h_.d_ff % 32 == 0) &&
                ((h_.n_head * h_.head_dim) % 32 == 0);
    upload_weights();
    alloc_kv_and_scratch();
    HIPCHECK(hipStreamSynchronize(st_));
}

Forward::~Forward() {
    if (st_) (void)hipStreamSynchronize(st_);
    vision_.reset();
    if (decode_graph_) (void)hipGraphExecDestroy(decode_graph_), decode_graph_ = nullptr;
    auto freep = [](auto*& p) {
        if (p) (void)hipFree(p), p = nullptr;
    };
    auto freeh = [](auto*& p) {
        if (p) (void)hipHostFree(p), p = nullptr;
    };
    freep(w_arena_), freep(inv_freq_dev_), freep(kv_buf_), freep(x_), freep(xn_), freep(q_), freep(k_), freep(v_);
    freep(attn_o_), freep(g_), freep(u_), freep(act_), freep(logits_), freep(part_o_), freep(part_m_), freep(part_s_);
    freep(x16_), freep(x8_), freep(w8_), freep(sx_), freep(sw_), freep(xq_buf_), freep(xq_meta_), freep(pos_dev_);
    freeh(host_emb_pin_), freeh(host_pos_pin_), freeh(host_logits_pin_);
    if (st_) (void)hipStreamDestroy(st_);
}

size_t Forward::vram_bytes() const { return vram_bytes_ + (vision_ ? vision_->vram_bytes() : 0); }

bool Forward::set_image_rows(const backend::ImageRows* rows) {
    if (rows && rows->width != (int)h_.d) return false;
    image_rows_ = rows;
    return true;
}

void Forward::upload_weights() {
    const size_t wb = gd_decoder_weight_bytes(m_, kMatvecReadPad);
    w_arena_ = static_cast<uint8_t*>(alloc_dev(wb, vram_bytes_));
    size_t off = 0;
    out_norm_ = upload_f32(*m_.output_norm(), w_arena_, off, st_);
    lm_head_ = upload_w(*m_.output(), w_arena_, off, st_);
    layers_.resize(h_.n_layer);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        const GraniteDoclingLayer& S = m_.layers()[l];
        LayerWeights& D = layers_[l];
        D.attn_norm = upload_f32(*S.attn_norm, w_arena_, off, st_);
        D.q = upload_w(*S.attn_q, w_arena_, off, st_);
        D.k = upload_w(*S.attn_k, w_arena_, off, st_);
        D.v = upload_w(*S.attn_v, w_arena_, off, st_);
        D.o = upload_w(*S.attn_output, w_arena_, off, st_);
        D.ffn_norm = upload_f32(*S.ffn_norm, w_arena_, off, st_);
        D.gate = upload_w(*S.ffn_gate, w_arena_, off, st_);
        D.up = upload_w(*S.ffn_up, w_arena_, off, st_);
        D.down = upload_w(*S.ffn_down, w_arena_, off, st_);
    }
    const std::vector<double> inv = gd_build_inv_freq(h_.n_rot, h_.rope_base);
    inv_freq_dev_ = static_cast<double*>(alloc_dev(inv.size() * sizeof(double), vram_bytes_));
    HIPCHECK(hipMemcpyAsync(inv_freq_dev_, inv.data(), inv.size() * sizeof(double), hipMemcpyHostToDevice, st_));
    HIPCHECK(hipStreamSynchronize(st_));
}

void Forward::alloc_kv_and_scratch() {
    const size_t one_kv = (size_t)max_ctx_ * h_.n_head_kv * h_.head_dim;
    kv_buf_ = static_cast<_Float16*>(alloc_dev((size_t)h_.n_layer * 2 * one_kv * sizeof(_Float16), vram_bytes_));
    kc_.resize(h_.n_layer);
    vc_.resize(h_.n_layer);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        kc_[l] = kv_buf_ + (size_t)(2 * l) * one_kv;
        vc_[l] = kv_buf_ + (size_t)(2 * l + 1) * one_kv;
    }
    attn_splits_ = gd_attn_splits(hip_mp_count());
    const int64_t env_chunk = env::integer("TONA_GD_CHUNK", 0);
    if (env_chunk > 0) {
        prefill_chunk_ = (int)std::clamp<int64_t>(env_chunk, 256, 4096);
    } else {
        size_t free_b = 0, tot_b = 0;
        const bool ok = hipMemGetInfo(&free_b, &tot_b) == hipSuccess;
        int64_t free_vram = ok ? (int64_t)free_b : 0;
        if (const double cap_gb = backend::vram_limit_gb(); cap_gb > 0.0)
            free_vram = std::min(free_vram, std::max<int64_t>(0, (int64_t)(cap_gb * 1e9) - (int64_t)vram_bytes_));
        const int64_t spare = std::max<int64_t>(0, free_vram - backend::vram_reserve_bytes(backend::priority()));
        const size_t w8_need = fp8_on_ ? gd_fp8_weight_scratch_bytes(h_) : 0;
        prefill_chunk_ = ok ? gd_prefill_chunk(spare, gd_scratch_per_token_bytes(h_, fp8_on_), w8_need) : 1024;
    }
    const size_t T = (size_t)prefill_chunk_;
    const size_t qd = (size_t)h_.n_head * h_.head_dim, kvd = (size_t)h_.n_head_kv * h_.head_dim;
    const size_t max_in = std::max<size_t>({h_.d, qd, h_.d_ff});
    const size_t max_out = std::max<size_t>({h_.d, qd, h_.d_ff, qd + 2 * kvd});
    x_ = static_cast<float*>(alloc_dev(T * h_.d * sizeof(float), vram_bytes_));
    xn_ = static_cast<float*>(alloc_dev(T * h_.d * sizeof(float), vram_bytes_));
    q_ = static_cast<float*>(alloc_dev(T * qd * sizeof(float), vram_bytes_));
    k_ = static_cast<float*>(alloc_dev(T * kvd * sizeof(float), vram_bytes_));
    v_ = static_cast<float*>(alloc_dev(T * kvd * sizeof(float), vram_bytes_));
    attn_o_ = static_cast<float*>(alloc_dev(qd * sizeof(float), vram_bytes_));
    g_ = static_cast<float*>(alloc_dev(T * h_.d_ff * sizeof(float), vram_bytes_));
    u_ = static_cast<float*>(alloc_dev(T * h_.d_ff * sizeof(float), vram_bytes_));
    act_ = static_cast<float*>(alloc_dev(h_.d_ff * sizeof(float), vram_bytes_));
    logits_ = static_cast<float*>(alloc_dev((size_t)h_.vocab * sizeof(float), vram_bytes_));
    part_o_ =
        static_cast<float*>(alloc_dev((size_t)h_.n_head * attn_splits_ * h_.head_dim * sizeof(float), vram_bytes_));
    part_m_ = static_cast<float*>(alloc_dev((size_t)h_.n_head * attn_splits_ * sizeof(float), vram_bytes_));
    part_s_ = static_cast<float*>(alloc_dev((size_t)h_.n_head * attn_splits_ * sizeof(float), vram_bytes_));
    x16_ = static_cast<_Float16*>(alloc_dev(T * max_in * sizeof(_Float16), vram_bytes_));
    if (fp8_on_) {
        w8_bytes_ = gd_fp8_weight_scratch_bytes(h_);
        x8_ = static_cast<uint8_t*>(alloc_dev(T * max_in, vram_bytes_));
        sx_ = static_cast<float*>(alloc_dev(T * sizeof(float), vram_bytes_));
        w8_ = static_cast<uint8_t*>(alloc_dev(w8_bytes_, vram_bytes_));
        sw_ = static_cast<float*>(alloc_dev(max_out * sizeof(float), vram_bytes_));
    }
    xq_buf_ = static_cast<int8_t*>(alloc_dev(max_in, vram_bytes_));
    xq_meta_ = static_cast<Q8Meta*>(alloc_dev((max_in / 32 + 1) * sizeof(Q8Meta), vram_bytes_));
    pos_dev_ = static_cast<int64_t*>(alloc_dev(sizeof(int64_t), vram_bytes_));
    HIPCHECK(hipHostMalloc(&host_emb_pin_, (size_t)h_.d * sizeof(float)));
    HIPCHECK(hipHostMalloc(&host_pos_pin_, sizeof(int64_t)));
    HIPCHECK(hipHostMalloc(&host_logits_pin_, (size_t)h_.vocab * sizeof(float)));
}

void Forward::embed_token_into(int32_t token, float* dst) const {
    if (backend::is_virtual_token(token)) {
        const float* r = backend::image_row(image_rows_, token);
        for (uint32_t i = 0; i < h_.d; ++i) dst[i] = r[i] * sc_.embedding;
    } else {
        if (token < 0 || token >= static_cast<int32_t>(h_.vocab))
            throw std::runtime_error("HIP granite_docling: token outside vocabulary");
        const std::vector<float> e = ref::dequant(*m_.tok_embd(), token, h_.d);
        for (uint32_t i = 0; i < h_.d; ++i) dst[i] = e[i] * sc_.embedding;
    }
}

void Forward::mv(const WeightView& w, const float* x, float* y, bool use_xq) const {
    MatvecTask t{w.type, w.in, w.out, w.ptr, x, y, {}};
    if (use_xq && matvec_q8_supported(w.type)) {
        t.xq = {xq_buf_, xq_meta_};
        matvec_q8(t, st_);
    } else {
        matvec(t, st_);
    }
}

void Forward::proj_wide(const WeightView& w, const _Float16* x16, float* y, int nt) const {
    const GemmQSeg seg{x16,
                       static_cast<const uint8_t*>(w.ptr),
                       y,
                       nt,
                       (int32_t)w.out,
                       (int32_t)w.in,
                       (int32_t)w.in,
                       (int32_t)w.out,
                       w.row_bytes};
    gemm_q(w.type, &seg, 1, st_);
}

void Forward::proj_fp8_prequant(const WeightView& w, float* y, int nt) const {
    const int64_t cap = (int64_t)(w8_bytes_ / (size_t)w.in);
    const int64_t step = std::max<int64_t>(128, (cap / 128) * 128);
    const uint8_t* const base = static_cast<const uint8_t*>(w.ptr);
    for (int64_t r0 = 0; r0 < w.out; r0 += step) {
        const int64_t rs = std::min(step, w.out - r0);
        dequant_fp8({w.type, rs, w.in, w.in}, base + r0 * w.row_bytes, w8_, sw_ + r0, st_);
        const Gemm8Seg s{x8_,         sx_,           w8_,           sw_ + r0,      y + r0,        nt,
                         (int32_t)rs, (int32_t)w.in, (int32_t)w.in, (int32_t)w.in, (int32_t)w.out};
        gemm_fp8(&s, 1, st_);
    }
}

void Forward::proj_fp8_qkv(const LayerWeights& L, int nt) const {
    proj_prefill(L.q, q_, nt, true);
    const size_t kb = (size_t)L.k.out * (size_t)L.k.in, vb = (size_t)L.v.out * (size_t)L.v.in;
    if (!fp8_on_ || L.k.in % 64 != 0 || L.k.in > 8192 || L.k.out < 512 || L.v.out < 512 || kb + vb > w8_bytes_) {
        proj_prefill(L.k, k_, nt, true);
        proj_prefill(L.v, v_, nt, true);
        return;
    }
    uint8_t* const wv = w8_ + kb;
    float* const swv = sw_ + L.k.out;
    dequant_fp8({L.k.type, L.k.out, L.k.in, L.k.in}, static_cast<const uint8_t*>(L.k.ptr), w8_, sw_, st_);
    dequant_fp8({L.v.type, L.v.out, L.v.in, L.v.in}, static_cast<const uint8_t*>(L.v.ptr), wv, swv, st_);
    const Gemm8Seg segs[2] = {
        {x8_, sx_, w8_, sw_, k_, nt, (int32_t)L.k.out, (int32_t)L.k.in, (int32_t)L.k.in, (int32_t)L.k.in,
         (int32_t)L.k.out},
        {x8_, sx_, wv, swv, v_, nt, (int32_t)L.v.out, (int32_t)L.v.in, (int32_t)L.v.in, (int32_t)L.v.in,
         (int32_t)L.v.out},
    };
    gemm_fp8(segs, 2, st_);
}

void Forward::proj_prefill(const WeightView& w, float* y, int nt, bool allow_fp8) const {
    if (allow_fp8 && fp8_on_ && (w.in % 64 == 0) && (w.in <= 8192) && (w.out >= 512))
        proj_fp8_prequant(w, y, nt);
    else
        proj_wide(w, x16_, y, nt);
}

void Forward::finish_logits(float* dst) const {
    if (sc_.inv_logits != 1.0f) launch_scale(logits_, sc_.inv_logits, h_.vocab, st_);
    if (dst) HIPCHECK(hipMemcpyAsync(dst, logits_, (size_t)h_.vocab * sizeof(float), hipMemcpyDeviceToHost, st_));
}

void Forward::decode_layer(uint32_t l, int64_t cur_pos, const int64_t* pos_dev, int splits) {
    const int d = (int)h_.d, ff = (int)h_.d_ff, nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim;
    const LayerWeights& L = layers_[l];
    const bool qkv_q8 = matvec_q8_supported(L.q.type) && matvec_q8_supported(L.k.type) && matvec_q8_supported(L.v.type);
    launch_add_rmsnorm_q8({x_, l > 0 ? xn_ : nullptr, L.attn_norm, qkv_q8 ? nullptr : xn_, xq_buf_, xq_meta_, d,
                           h_.rms_eps, sc_.residual},
                          st_);
    mv(L.q, xn_, q_, true);
    mv(L.k, xn_, k_, true);
    mv(L.v, xn_, v_, true);
    launch_rope_kv({q_, k_, v_, kc_[l], vc_[l], inv_freq_dev_, nh, nkv, hd, (int)h_.n_rot, 1, cur_pos, pos_dev}, st_);
    const bool o_q8 = matvec_q8_supported(L.o.type);
    const AttnArgs aa{
        q_,     kc_[l],  vc_[l],        part_o_, part_m_, part_s_, o_q8 ? nullptr : attn_o_, nullptr, nh, nkv, hd, 1,
        splits, cur_pos, sc_.attention, pos_dev, xq_buf_, xq_meta_};
    if (!launch_attn_decode_gqa(aa, st_)) {
        AttnArgs la = aa;
        la.out = attn_o_;
        la.xq = nullptr;
        la.xqm = nullptr;
        launch_attn_decode(la, st_);
        quantize_q8(attn_o_, (int64_t)nh * hd, {xq_buf_, xq_meta_}, st_);
    }
    mv(L.o, attn_o_, xn_, true);
    const bool gu_q8 = matvec_q8_supported(L.gate.type) && matvec_q8_supported(L.up.type);
    launch_add_rmsnorm_q8({x_, xn_, L.ffn_norm, gu_q8 ? nullptr : xn_, xq_buf_, xq_meta_, d, h_.rms_eps, sc_.residual},
                          st_);
    mv(L.gate, xn_, g_, true);
    mv(L.up, xn_, u_, true);
    const bool dn_q8 = matvec_q8_supported(L.down.type);
    launch_swiglu_q8({g_, u_, dn_q8 ? nullptr : act_, xq_buf_, xq_meta_, ff}, st_);
    mv(L.down, act_, xn_, true);
}

void Forward::record_decode_step(int64_t cur_pos, const int64_t* pos_dev, bool with_logits) {
    const int d = (int)h_.d;
    const int splits = pos_dev ? attn_splits_ : ((cur_pos + 1 >= 64) ? attn_splits_ : 1);
    for (uint32_t l = 0; l < h_.n_layer; ++l) decode_layer(l, cur_pos, pos_dev, splits);
    if (with_logits) {
        const bool lm_q8 = matvec_q8_supported(lm_head_.type);
        launch_add_rmsnorm_q8(
            {x_, xn_, out_norm_, lm_q8 ? nullptr : xn_, xq_buf_, xq_meta_, d, h_.rms_eps, sc_.residual}, st_);
        mv(lm_head_, xn_, logits_, true);
        if (sc_.inv_logits != 1.0f) launch_scale(logits_, sc_.inv_logits, h_.vocab, st_);
    } else {
        launch_scaled_add(x_, xn_, sc_.residual, d, st_);
    }
}

void Forward::ensure_decode_graph() {
    if (decode_graph_) return;
    HipGraphHandle g;
    {
        HipStreamCaptureGuard cap{st_, hipStreamCaptureModeThreadLocal};
        record_decode_step(0, pos_dev_, true);
        cap.end(g);
    }
    HIPCHECK(hipGraphInstantiate(&decode_graph_, g.get(), nullptr, nullptr, 0));
}

void Forward::stage_decode_input(int32_t token, bool with_pos) {
    embed_token_into(token, host_emb_pin_);
    HIPCHECK(hipMemcpyAsync(x_, host_emb_pin_, (size_t)h_.d * sizeof(float), hipMemcpyHostToDevice, st_));
    if (with_pos) {
        *host_pos_pin_ = pos_;
        HIPCHECK(hipMemcpyAsync(pos_dev_, host_pos_pin_, sizeof(int64_t), hipMemcpyHostToDevice, st_));
    }
}

void Forward::fetch_logits_pinned(float* dst) const {
    HIPCHECK(hipMemcpyAsync(host_logits_pin_, logits_, (size_t)h_.vocab * sizeof(float), hipMemcpyDeviceToHost, st_));
    HIPCHECK(hipStreamSynchronize(st_));
    std::memcpy(dst, host_logits_pin_, (size_t)h_.vocab * sizeof(float));
}

void Forward::run_decode_one(int32_t token, float* logits_out) {
    stage_decode_input(token, true);
    if (graph_on_ && decode_warm_) {
        ensure_decode_graph();
        HIPCHECK(hipGraphLaunch(decode_graph_, st_));
    } else {
        record_decode_step(pos_, pos_dev_, true);
        decode_warm_ = true;
    }
    fetch_logits_pinned(logits_out);
    pos_ += 1;
}

void Forward::run_narrow_legacy(int64_t cur_pos, bool want_logits, const std::vector<const float*>* ds_host) {
    const int d = (int)h_.d, ff = (int)h_.d_ff, nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim;
    const int splits = (cur_pos + 1 >= 256) ? attn_splits_ : 1;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        const LayerWeights& L = layers_[l];
        launch_rmsnorm({x_, L.attn_norm, xn_, nullptr, d, 1, h_.rms_eps}, st_);
        quantize_q8(xn_, d, {xq_buf_, xq_meta_}, st_);
        mv(L.q, xn_, q_, true);
        mv(L.k, xn_, k_, true);
        mv(L.v, xn_, v_, true);
        launch_rope_kv({q_, k_, v_, kc_[l], vc_[l], inv_freq_dev_, nh, nkv, hd, (int)h_.n_rot, 1, cur_pos}, st_);
        launch_attn_decode({q_, kc_[l], vc_[l], part_o_, part_m_, part_s_, attn_o_, nullptr, nh, nkv, hd, 1, splits,
                            cur_pos, sc_.attention},
                           st_);
        quantize_q8(attn_o_, (int64_t)nh * hd, {xq_buf_, xq_meta_}, st_);
        mv(L.o, attn_o_, xn_, true);
        launch_scaled_add(x_, xn_, sc_.residual, d, st_);
        launch_rmsnorm({x_, L.ffn_norm, xn_, nullptr, d, 1, h_.rms_eps}, st_);
        quantize_q8(xn_, d, {xq_buf_, xq_meta_}, st_);
        mv(L.gate, xn_, g_, true);
        mv(L.up, xn_, u_, true);
        launch_swiglu(g_, u_, act_, nullptr, ff, st_);
        quantize_q8(act_, ff, {xq_buf_, xq_meta_}, st_);
        mv(L.down, act_, xn_, true);
        launch_scaled_add(x_, xn_, sc_.residual, d, st_);
        if (ds_host && l < ds_host->size() && (*ds_host)[l] != nullptr) {
            HIPCHECK(hipMemcpyAsync(xn_, (*ds_host)[l], (size_t)d * sizeof(float), hipMemcpyHostToDevice, st_));
            launch_scaled_add(x_, xn_, 1.0f, d, st_);
        }
    }
    if (want_logits) {
        launch_rmsnorm({x_, out_norm_, xn_, nullptr, d, 1, h_.rms_eps}, st_);
        quantize_q8(xn_, d, {xq_buf_, xq_meta_}, st_);
        mv(lm_head_, xn_, logits_, true);
        if (sc_.inv_logits != 1.0f) launch_scale(logits_, sc_.inv_logits, h_.vocab, st_);
    }
}

void Forward::run_narrow(const int32_t* tokens, int n, int n_logits, float* logits_out) {
    const bool fused_ok = (h_.d % 32 == 0) && (h_.d_ff % 32 == 0) && ((h_.n_head * h_.head_dim) % 32 == 0);
    if (n == 1 && n_logits == 1 && fused_ok) {
        run_decode_one(tokens[0], logits_out);
        return;
    }
    for (int t = 0; t < n; ++t) {
        stage_decode_input(tokens[t], false);
        const int64_t cur_pos = pos_ + t;
        const bool want_logits = t >= n - n_logits;
        if (fused_ok)
            record_decode_step(cur_pos, nullptr, want_logits);
        else
            run_narrow_legacy(cur_pos, want_logits, nullptr);
        if (want_logits) fetch_logits_pinned(logits_out + (size_t)(t - (n - n_logits)) * h_.vocab);
    }
    pos_ += n;
}

void Forward::run_wide_attn(uint32_t l, int n, bool prev_flushed) {
    const int d = (int)h_.d, nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim, qd = nh * hd;
    const LayerWeights& L = layers_[l];
    const bool need_f16 = !fp8_on_ || L.q.out < 512 || L.k.out < 512 || L.v.out < 512;
    const float* add = (l > 0 && !prev_flushed) ? xn_ : nullptr;
    launch_add_rmsnorm_fp8({x_, add, L.attn_norm, need_f16 ? x16_ : nullptr, fp8_on_ ? x8_ : nullptr,
                            fp8_on_ ? sx_ : nullptr, d, n, h_.rms_eps, sc_.residual},
                           st_);
    proj_fp8_qkv(L, n);
    launch_rope_kv({q_, k_, v_, kc_[l], vc_[l], inv_freq_dev_, nh, nkv, hd, (int)h_.n_rot, n, pos_}, st_);
    launch_attn_prefill(
        {q_, kc_[l], vc_[l], nullptr, nullptr, nullptr, nullptr, x16_, nh, nkv, hd, n, 1, pos_, sc_.attention}, st_);
    if (fp8_out_ && (qd % 64 == 0) && (qd <= 8192) && (L.o.out >= 512)) {
        to_fp8_rows({x16_, qd, n, qd, x8_, qd, sx_}, st_);
        proj_fp8_prequant(L.o, xn_, n);
    } else {
        proj_wide(L.o, x16_, xn_, n);
    }
}

void Forward::run_wide_ffn(uint32_t l, int n) {
    const int d = (int)h_.d, ff = (int)h_.d_ff;
    const LayerWeights& L = layers_[l];
    const bool need_f16 = !fp8_on_ || L.gate.out < 512 || L.up.out < 512;
    launch_add_rmsnorm_fp8({x_, xn_, L.ffn_norm, need_f16 ? x16_ : nullptr, fp8_on_ ? x8_ : nullptr,
                            fp8_on_ ? sx_ : nullptr, d, n, h_.rms_eps, sc_.residual},
                           st_);
    proj_prefill(L.gate, g_, n, true);
    proj_prefill(L.up, u_, n, true);
    const bool down_fp8 = fp8_out_ && (ff % 64 == 0) && (ff <= 8192) && (L.down.out >= 512);
    launch_swiglu_fp8({g_, u_, down_fp8 ? nullptr : x16_, down_fp8 ? x8_ : nullptr, down_fp8 ? sx_ : nullptr, n, ff},
                      st_);
    proj_prefill(L.down, xn_, n, down_fp8);
}

bool Forward::run_wide_layer(uint32_t l, int n, bool prev_flushed, const DeepStackView& ds) {
    run_wide_attn(l, n, prev_flushed);
    run_wide_ffn(l, n);
    if (ds.layers && ds.img_slot && l < ds.layers->size() && (*ds.layers)[l] != nullptr) {
        launch_scaled_add(x_, xn_, sc_.residual, (int64_t)n * h_.d, st_);
        launch_deepstack_add(x_, (*ds.layers)[l], ds.img_slot, n, (int)h_.d, st_);
        return true;
    }
    return false;
}

void Forward::run_wide_embedded(const float* host_emb, int n, int n_logits, float* logits_out,
                                const DeepStackView& ds) {
    const int d = (int)h_.d;
    HIPCHECK(hipMemcpyAsync(x_, host_emb, (size_t)n * d * sizeof(float), hipMemcpyHostToDevice, st_));
    bool flushed = false;
    for (uint32_t l = 0; l < h_.n_layer; ++l) flushed = run_wide_layer(l, n, flushed, ds);
    if (!flushed) launch_scaled_add(x_, xn_, sc_.residual, (int64_t)n * d, st_);
    for (int t = n - n_logits; t < n; ++t) {
        launch_rmsnorm({x_ + (size_t)t * d, out_norm_, xn_, nullptr, d, 1, h_.rms_eps}, st_);
        quantize_q8(xn_, d, {xq_buf_, xq_meta_}, st_);
        mv(lm_head_, xn_, logits_, true);
        finish_logits(logits_out + (size_t)(t - (n - n_logits)) * h_.vocab);
    }
    pos_ += n;
    if (n_logits > 0) HIPCHECK(hipStreamSynchronize(st_));
}

void Forward::run(const int32_t* tokens, int n, int n_logits, float* logits_out) {
    if (n <= 0) return;
    if (pos_ + n > max_ctx_) throw std::runtime_error("HIP granite_docling: context length exceeded");
    const bool wide_ok = n >= 16 && (h_.d % 32 == 0) && (h_.d_ff % 32 == 0) && ((h_.n_head * h_.head_dim) % 32 == 0);
    if (!wide_ok) {
        run_narrow(tokens, n, n_logits, logits_out);
        return;
    }
    host_emb_.resize((size_t)n * h_.d);
    for (int t = 0; t < n; ++t) embed_token_into(tokens[t], host_emb_.data() + (size_t)t * h_.d);
    for (int off = 0; off < n; off += prefill_chunk_) {
        const int c = std::min(prefill_chunk_, n - off);
        const int rem_after = n - (off + c);
        const int nl = std::max(0, std::min(c, n_logits - rem_after));
        float* out = nl > 0 ? logits_out + (size_t)(n_logits - rem_after - nl) * h_.vocab : nullptr;
        run_wide_embedded(host_emb_.data() + (size_t)off * h_.d, c, nl, out, {});
    }
    if (n_logits == 0) HIPCHECK(hipStreamSynchronize(st_));
}

}  // namespace tona::gpu::granite_docling
