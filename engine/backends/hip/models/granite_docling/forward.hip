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

template <typename T>
HipDevPtr<T> alloc_dev(size_t bytes, size_t& total) {
    HipDevPtr<T> p;
    p.alloc(std::max<size_t>(bytes, 16));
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
    gd_check_shapes(h_);
    try {
        st_.create();
        fp8_on_ = device_supports_fp8() && env::integer("TONA_GD_FP8", 1) != 0 && (h_.d % 64 == 0) &&
                  (h_.d_ff % 64 == 0) && (h_.d <= 8192) && (h_.d_ff <= 8192);
        fp8_out_ = fp8_on_ && env::integer("TONA_GD_FP8_OUT", 1) != 0;
        graph_on_ = env::integer("TONA_GD_GRAPH", 1) != 0 && (h_.d % 32 == 0) && (h_.d_ff % 32 == 0) &&
                    ((h_.n_head * h_.head_dim) % 32 == 0);
        upload_weights();
        alloc_kv_and_scratch();
        HIPCHECK(hipStreamSynchronize(st_.get()));
    } catch (...) {
        if (st_.get()) (void)hipStreamSynchronize(st_.get());
        throw;
    }
}

Forward::~Forward() {
    if (st_.get()) (void)hipStreamSynchronize(st_.get());
}

size_t Forward::vram_bytes() const { return vram_bytes_ + (vision_ ? vision_->vram_bytes() : 0); }

bool Forward::set_image_rows(const backend::ImageRows* rows) {
    if (rows && rows->width != (int)h_.d) return false;
    image_rows_ = rows;
    return true;
}

void Forward::upload_weights() {
    const size_t wb = gd_decoder_weight_bytes(m_, kMatvecReadPad);
    w_arena_ = alloc_dev<uint8_t>(wb, vram_bytes_);
    size_t off = 0;
    out_norm_ = upload_f32(*m_.output_norm(), w_arena_.get(), off, st_.get());
    lm_head_ = upload_w(*m_.output(), w_arena_.get(), off, st_.get());
    layers_.resize(h_.n_layer);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        const GraniteDoclingLayer& S = m_.layers()[l];
        LayerWeights& D = layers_[l];
        D.attn_norm = upload_f32(*S.attn_norm, w_arena_.get(), off, st_.get());
        D.q = upload_w(*S.attn_q, w_arena_.get(), off, st_.get());
        D.k = upload_w(*S.attn_k, w_arena_.get(), off, st_.get());
        D.v = upload_w(*S.attn_v, w_arena_.get(), off, st_.get());
        D.o = upload_w(*S.attn_output, w_arena_.get(), off, st_.get());
        D.ffn_norm = upload_f32(*S.ffn_norm, w_arena_.get(), off, st_.get());
        D.gate = upload_w(*S.ffn_gate, w_arena_.get(), off, st_.get());
        D.up = upload_w(*S.ffn_up, w_arena_.get(), off, st_.get());
        D.down = upload_w(*S.ffn_down, w_arena_.get(), off, st_.get());
    }
    const std::vector<double> inv = gd_build_inv_freq(h_.n_rot, h_.rope_base);
    inv_freq_dev_ = alloc_dev<double>(inv.size() * sizeof(double), vram_bytes_);
    HIPCHECK(
        hipMemcpyAsync(inv_freq_dev_.get(), inv.data(), inv.size() * sizeof(double), hipMemcpyHostToDevice, st_.get()));
    HIPCHECK(hipStreamSynchronize(st_.get()));
}

void Forward::alloc_kv_and_scratch() {
    const size_t one_kv = (size_t)max_ctx_ * h_.n_head_kv * h_.head_dim;
    kv_buf_ = alloc_dev<_Float16>((size_t)h_.n_layer * 2 * one_kv * sizeof(_Float16), vram_bytes_);
    kc_.resize(h_.n_layer);
    vc_.resize(h_.n_layer);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        kc_[l] = kv_buf_.get() + (size_t)(2 * l) * one_kv;
        vc_[l] = kv_buf_.get() + (size_t)(2 * l + 1) * one_kv;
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
    x_ = alloc_dev<float>(T * h_.d * sizeof(float), vram_bytes_);
    xn_ = alloc_dev<float>(T * h_.d * sizeof(float), vram_bytes_);
    q_ = alloc_dev<float>(T * qd * sizeof(float), vram_bytes_);
    k_ = alloc_dev<float>(T * kvd * sizeof(float), vram_bytes_);
    v_ = alloc_dev<float>(T * kvd * sizeof(float), vram_bytes_);
    attn_o_ = alloc_dev<float>(qd * sizeof(float), vram_bytes_);
    g_ = alloc_dev<float>(T * h_.d_ff * sizeof(float), vram_bytes_);
    u_ = alloc_dev<float>(T * h_.d_ff * sizeof(float), vram_bytes_);
    act_ = alloc_dev<float>(h_.d_ff * sizeof(float), vram_bytes_);
    logits_ = alloc_dev<float>((size_t)h_.vocab * sizeof(float), vram_bytes_);
    part_o_ = alloc_dev<float>((size_t)h_.n_head * attn_splits_ * h_.head_dim * sizeof(float), vram_bytes_);
    part_m_ = alloc_dev<float>((size_t)h_.n_head * attn_splits_ * sizeof(float), vram_bytes_);
    part_s_ = alloc_dev<float>((size_t)h_.n_head * attn_splits_ * sizeof(float), vram_bytes_);
    x16_ = alloc_dev<_Float16>(T * max_in * sizeof(_Float16), vram_bytes_);
    if (fp8_on_) {
        w8_bytes_ = gd_fp8_weight_scratch_bytes(h_);
        x8_ = alloc_dev<uint8_t>(T * max_in, vram_bytes_);
        sx_ = alloc_dev<float>(T * sizeof(float), vram_bytes_);
        w8_ = alloc_dev<uint8_t>(w8_bytes_, vram_bytes_);
        sw_ = alloc_dev<float>(max_out * sizeof(float), vram_bytes_);
    }
    xq_buf_ = alloc_dev<int8_t>(max_in, vram_bytes_);
    xq_meta_ = alloc_dev<Q8Meta>((max_in / 32 + 1) * sizeof(Q8Meta), vram_bytes_);
    pos_dev_ = alloc_dev<int64_t>(sizeof(int64_t), vram_bytes_);
    host_emb_pin_.alloc((size_t)h_.d * sizeof(float));
    host_pos_pin_.alloc(sizeof(int64_t));
    host_logits_pin_.alloc((size_t)h_.vocab * sizeof(float));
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
    if (use_xq && quantize_q8_len_supported(w.in) && matvec_q8_direct_supported(w.type)) {
        t.xq = {xq_buf_.get(), xq_meta_.get()};
        matvec_q8(t, st_.get());
    } else {
        matvec(t, st_.get());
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
    gemm_q(w.type, &seg, 1, st_.get());
}

void Forward::proj_fp8_prequant(const WeightView& w, float* y, int nt) const {
    const int64_t cap = (int64_t)(w8_bytes_ / (size_t)w.in);
    const int64_t step = std::max<int64_t>(128, (cap / 128) * 128);
    const uint8_t* const base = static_cast<const uint8_t*>(w.ptr);
    for (int64_t r0 = 0; r0 < w.out; r0 += step) {
        const int64_t rs = std::min(step, w.out - r0);
        dequant_fp8({w.type, rs, w.in, w.in}, base + r0 * w.row_bytes, w8_.get(), sw_.get() + r0, st_.get());
        const Gemm8Seg s{x8_.get(),   sx_.get(),     w8_.get(),     sw_.get() + r0, y + r0,        nt,
                         (int32_t)rs, (int32_t)w.in, (int32_t)w.in, (int32_t)w.in,  (int32_t)w.out};
        gemm_fp8(&s, 1, st_.get());
    }
}

void Forward::proj_fp8_qkv(const LayerWeights& L, int nt) const {
    proj_prefill(L.q, q_.get(), nt, true);
    const size_t kb = (size_t)L.k.out * (size_t)L.k.in, vb = (size_t)L.v.out * (size_t)L.v.in;
    if (!fp8_on_ || L.k.in % 64 != 0 || L.k.in > 8192 || L.k.out < 512 || L.v.out < 512 || kb + vb > w8_bytes_) {
        proj_prefill(L.k, k_.get(), nt, true);
        proj_prefill(L.v, v_.get(), nt, true);
        return;
    }
    uint8_t* const wv = w8_.get() + kb;
    float* const swv = sw_.get() + L.k.out;
    dequant_fp8({L.k.type, L.k.out, L.k.in, L.k.in}, static_cast<const uint8_t*>(L.k.ptr), w8_.get(), sw_.get(),
                st_.get());
    dequant_fp8({L.v.type, L.v.out, L.v.in, L.v.in}, static_cast<const uint8_t*>(L.v.ptr), wv, swv, st_.get());
    const Gemm8Seg segs[2] = {
        {x8_.get(), sx_.get(), w8_.get(), sw_.get(), k_.get(), nt, (int32_t)L.k.out, (int32_t)L.k.in, (int32_t)L.k.in,
         (int32_t)L.k.in, (int32_t)L.k.out},
        {x8_.get(), sx_.get(), wv, swv, v_.get(), nt, (int32_t)L.v.out, (int32_t)L.v.in, (int32_t)L.v.in,
         (int32_t)L.v.in, (int32_t)L.v.out},
    };
    gemm_fp8(segs, 2, st_.get());
}

void Forward::proj_prefill(const WeightView& w, float* y, int nt, bool allow_fp8) const {
    if (allow_fp8 && fp8_on_ && (w.in % 64 == 0) && (w.in <= 8192) && (w.out >= 512))
        proj_fp8_prequant(w, y, nt);
    else
        proj_wide(w, x16_.get(), y, nt);
}

void Forward::finish_logits(float* dst) const {
    if (sc_.inv_logits != 1.0f) launch_scale(logits_.get(), sc_.inv_logits, h_.vocab, st_.get());
    if (dst)
        HIPCHECK(
            hipMemcpyAsync(dst, logits_.get(), (size_t)h_.vocab * sizeof(float), hipMemcpyDeviceToHost, st_.get()));
}

void Forward::decode_layer(uint32_t l, int64_t cur_pos, const int64_t* pos_dev, int splits) {
    const int d = (int)h_.d, ff = (int)h_.d_ff, nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim;
    const LayerWeights& L = layers_[l];
    const bool qkv_q8 = matvec_q8_direct_supported(L.q.type) && matvec_q8_direct_supported(L.k.type) &&
                        matvec_q8_direct_supported(L.v.type);
    launch_add_rmsnorm_q8({x_.get(), l > 0 ? xn_.get() : nullptr, L.attn_norm, qkv_q8 ? nullptr : xn_.get(),
                           xq_buf_.get(), xq_meta_.get(), d, h_.rms_eps, sc_.residual},
                          st_.get());
    mv(L.q, xn_.get(), q_.get(), true);
    mv(L.k, xn_.get(), k_.get(), true);
    mv(L.v, xn_.get(), v_.get(), true);
    launch_rope_kv({q_.get(), k_.get(), v_.get(), kc_[l], vc_[l], inv_freq_dev_.get(), nh, nkv, hd, (int)h_.n_rot, 1,
                    cur_pos, pos_dev},
                   st_.get());
    const bool o_q8 = matvec_q8_direct_supported(L.o.type);
    const AttnArgs aa{q_.get(),
                      kc_[l],
                      vc_[l],
                      part_o_.get(),
                      part_m_.get(),
                      part_s_.get(),
                      o_q8 ? nullptr : attn_o_.get(),
                      nullptr,
                      nh,
                      nkv,
                      hd,
                      1,
                      splits,
                      cur_pos,
                      sc_.attention,
                      pos_dev,
                      xq_buf_.get(),
                      xq_meta_.get()};
    bool o_xq = true;
    if (!launch_attn_decode_gqa(aa, st_.get())) {
        AttnArgs la = aa;
        la.out = attn_o_.get();
        la.xq = nullptr;
        la.xqm = nullptr;
        launch_attn_decode(la, st_.get());
        o_xq = maybe_quantize_q8(attn_o_.get(), (int64_t)nh * hd, {xq_buf_.get(), xq_meta_.get()}, st_.get());
    }
    mv(L.o, attn_o_.get(), xn_.get(), o_xq);
    const bool gu_q8 = matvec_q8_direct_supported(L.gate.type) && matvec_q8_direct_supported(L.up.type);
    launch_add_rmsnorm_q8({x_.get(), xn_.get(), L.ffn_norm, gu_q8 ? nullptr : xn_.get(), xq_buf_.get(), xq_meta_.get(),
                           d, h_.rms_eps, sc_.residual},
                          st_.get());
    mv(L.gate, xn_.get(), g_.get(), true);
    mv(L.up, xn_.get(), u_.get(), true);
    const bool dn_q8 = matvec_q8_direct_supported(L.down.type);
    launch_swiglu_q8({g_.get(), u_.get(), dn_q8 ? nullptr : act_.get(), xq_buf_.get(), xq_meta_.get(), ff}, st_.get());
    mv(L.down, act_.get(), xn_.get(), true);
}

void Forward::record_decode_step(int64_t cur_pos, const int64_t* pos_dev, bool with_logits) {
    const int d = (int)h_.d;
    // One split count for every pass and position: the key chunks and their merge order fix the rounding of the
    // softmax sums (docs/backends/README.md#bit-identity)
    const int splits = attn_splits_;
    for (uint32_t l = 0; l < h_.n_layer; ++l) decode_layer(l, cur_pos, pos_dev, splits);
    if (with_logits) {
        const bool lm_q8 = matvec_q8_direct_supported(lm_head_.type);
        launch_add_rmsnorm_q8({x_.get(), xn_.get(), out_norm_, lm_q8 ? nullptr : xn_.get(), xq_buf_.get(),
                               xq_meta_.get(), d, h_.rms_eps, sc_.residual},
                              st_.get());
        mv(lm_head_, xn_.get(), logits_.get(), true);
        if (sc_.inv_logits != 1.0f) launch_scale(logits_.get(), sc_.inv_logits, h_.vocab, st_.get());
    } else {
        launch_scaled_add(x_.get(), xn_.get(), sc_.residual, d, st_.get());
    }
}

void Forward::ensure_decode_graph() {
    if (decode_graph_) return;
    HipGraphHandle g;
    {
        HipStreamCaptureGuard cap{st_.get(), hipStreamCaptureModeThreadLocal};
        record_decode_step(0, pos_dev_.get(), true);
        cap.end(g);
    }
    HIPCHECK(hipGraphInstantiate(decode_graph_.put(), g.get(), nullptr, nullptr, 0));
}

void Forward::stage_decode_input(int32_t token, bool with_pos) {
    embed_token_into(token, host_emb_pin_.get());
    HIPCHECK(
        hipMemcpyAsync(x_.get(), host_emb_pin_.get(), (size_t)h_.d * sizeof(float), hipMemcpyHostToDevice, st_.get()));
    if (with_pos) {
        *host_pos_pin_.get() = pos_;
        HIPCHECK(
            hipMemcpyAsync(pos_dev_.get(), host_pos_pin_.get(), sizeof(int64_t), hipMemcpyHostToDevice, st_.get()));
    }
}

void Forward::fetch_logits_pinned(float* dst) const {
    HIPCHECK(hipMemcpyAsync(host_logits_pin_.get(), logits_.get(), (size_t)h_.vocab * sizeof(float),
                            hipMemcpyDeviceToHost, st_.get()));
    HIPCHECK(hipStreamSynchronize(st_.get()));
    std::memcpy(dst, host_logits_pin_.get(), (size_t)h_.vocab * sizeof(float));
}

void Forward::run_decode_one(int32_t token, float* logits_out) {
    stage_decode_input(token, true);
    if (graph_on_ && decode_warm_) {
        ensure_decode_graph();
        HIPCHECK(hipGraphLaunch(decode_graph_.get(), st_.get()));
    } else {
        record_decode_step(pos_, pos_dev_.get(), true);
        decode_warm_ = true;
    }
    fetch_logits_pinned(logits_out);
    pos_ += 1;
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
        if (want_logits)
            fetch_logits_pinned(logits_out + (size_t)(t - (n - n_logits)) * h_.vocab);
        else
            HIPCHECK(hipStreamSynchronize(st_.get()));
    }
    pos_ += n;
}

void Forward::run_wide_attn(uint32_t l, int n, bool prev_flushed) {
    const int d = (int)h_.d, nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim, qd = nh * hd;
    const LayerWeights& L = layers_[l];
    const bool need_f16 = !fp8_on_ || L.q.out < 512 || L.k.out < 512 || L.v.out < 512;
    const float* add = (l > 0 && !prev_flushed) ? xn_.get() : nullptr;
    launch_add_rmsnorm_fp8({x_.get(), add, L.attn_norm, need_f16 ? x16_.get() : nullptr, fp8_on_ ? x8_.get() : nullptr,
                            fp8_on_ ? sx_.get() : nullptr, d, n, h_.rms_eps, sc_.residual},
                           st_.get());
    proj_fp8_qkv(L, n);
    launch_rope_kv(
        {q_.get(), k_.get(), v_.get(), kc_[l], vc_[l], inv_freq_dev_.get(), nh, nkv, hd, (int)h_.n_rot, n, pos_},
        st_.get());
    launch_attn_prefill({q_.get(), kc_[l], vc_[l], nullptr, nullptr, nullptr, nullptr, x16_.get(), nh, nkv, hd, n, 1,
                         pos_, sc_.attention},
                        st_.get());
    if (fp8_out_ && (qd % 64 == 0) && (qd <= 8192) && (L.o.out >= 512)) {
        to_fp8_rows({x16_.get(), qd, n, qd, x8_.get(), qd, sx_.get()}, st_.get());
        proj_fp8_prequant(L.o, xn_.get(), n);
    } else {
        proj_wide(L.o, x16_.get(), xn_.get(), n);
    }
}

void Forward::run_wide_ffn(uint32_t l, int n) {
    const int d = (int)h_.d, ff = (int)h_.d_ff;
    const LayerWeights& L = layers_[l];
    const bool need_f16 = !fp8_on_ || L.gate.out < 512 || L.up.out < 512;
    launch_add_rmsnorm_fp8(
        {x_.get(), xn_.get(), L.ffn_norm, need_f16 ? x16_.get() : nullptr, fp8_on_ ? x8_.get() : nullptr,
         fp8_on_ ? sx_.get() : nullptr, d, n, h_.rms_eps, sc_.residual},
        st_.get());
    proj_prefill(L.gate, g_.get(), n, true);
    proj_prefill(L.up, u_.get(), n, true);
    const bool down_fp8 = fp8_out_ && (ff % 64 == 0) && (ff <= 8192) && (L.down.out >= 512);
    launch_swiglu_fp8({g_.get(), u_.get(), down_fp8 ? nullptr : x16_.get(), down_fp8 ? x8_.get() : nullptr,
                       down_fp8 ? sx_.get() : nullptr, n, ff},
                      st_.get());
    proj_prefill(L.down, xn_.get(), n, down_fp8);
}

bool Forward::run_wide_layer(uint32_t l, int n, bool prev_flushed, const DeepStackView& ds) {
    run_wide_attn(l, n, prev_flushed);
    run_wide_ffn(l, n);
    if (ds.layers && ds.img_slot && l < ds.layers->size() && (*ds.layers)[l] != nullptr) {
        launch_scaled_add(x_.get(), xn_.get(), sc_.residual, (int64_t)n * h_.d, st_.get());
        launch_deepstack_add(x_.get(), (*ds.layers)[l], ds.img_slot, n, (int)h_.d, st_.get());
        return true;
    }
    return false;
}

void Forward::run_wide_embedded(const float* host_emb, int n, int n_logits, float* logits_out,
                                const DeepStackView& ds) {
    const int d = (int)h_.d;
    HIPCHECK(hipMemcpyAsync(x_.get(), host_emb, (size_t)n * d * sizeof(float), hipMemcpyHostToDevice, st_.get()));
    bool flushed = false;
    for (uint32_t l = 0; l < h_.n_layer; ++l) flushed = run_wide_layer(l, n, flushed, ds);
    if (!flushed) launch_scaled_add(x_.get(), xn_.get(), sc_.residual, (int64_t)n * d, st_.get());
    for (int t = n - n_logits; t < n; ++t) {
        launch_rmsnorm({x_.get() + (size_t)t * d, out_norm_, xn_.get(), nullptr, d, 1, h_.rms_eps}, st_.get());
        const bool lm_xq = maybe_quantize_q8(xn_.get(), d, {xq_buf_.get(), xq_meta_.get()}, st_.get());
        mv(lm_head_, xn_.get(), logits_.get(), lm_xq);
        finish_logits(logits_out + (size_t)(t - (n - n_logits)) * h_.vocab);
    }
    pos_ += n;
    if (n_logits > 0) HIPCHECK(hipStreamSynchronize(st_.get()));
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
    if (n_logits == 0) HIPCHECK(hipStreamSynchronize(st_.get()));
}

}  // namespace tona::gpu::granite_docling
