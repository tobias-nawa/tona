#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/kernels/gemm/gemm.h"
#include "backends/hip/models/ministral3/forward.h"
#include "backends/hip/models/ministral3/kernels.h"
#include "base/env.h"
#include "models/ref/ref_ops.h"

namespace tona::gpu::ministral3 {

namespace {

constexpr size_t kAlign = 256;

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

size_t align_up(size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

size_t padded_bytes(const TensorInfo& t) { return align_up(t.bytes + kMatvecReadPad); }

void* alloc_dev(size_t bytes, size_t& total) {
    void* p = nullptr;
    HIPCHECK(hipMalloc(&p, std::max<size_t>(bytes, 16)));
    total += bytes;
    return p;
}

WeightView upload_w(const TensorInfo& t, uint8_t* arena, size_t& off, hipStream_t st) {
    uint8_t* dst = arena + off;
    HIPCHECK(hipMemcpyAsync(dst, t.data, t.bytes, hipMemcpyHostToDevice, st));
    off += padded_bytes(t);
    const int64_t in = (int64_t)t.dims[0];
    const int64_t out = (int64_t)t.dims[1];
    return {dst, t.type, in, out, (int64_t)(t.bytes / (size_t)out)};
}

const float* upload_f32(const TensorInfo& t, uint8_t* arena, size_t& off, hipStream_t st) {
    float* dst = reinterpret_cast<float*>(arena + off);
    if (t.type == 0) {
        HIPCHECK(hipMemcpyAsync(dst, t.data, t.bytes, hipMemcpyHostToDevice, st));
    } else {
        const std::vector<float> tmp = ref::dequant(t, 0, t.dims[0]);
        HIPCHECK(hipMemcpyAsync(dst, tmp.data(), tmp.size() * 4, hipMemcpyHostToDevice, st));
    }
    off += align_up((size_t)t.dims[0] * 4 + kMatvecReadPad);
    return dst;
}

}  // namespace

size_t Forward::weight_bytes(const Mistral3Model& m) {
    size_t n = align_up((size_t)m.hp().d * 4 + kMatvecReadPad) + padded_bytes(*m.output());
    for (const Mistral3Layer& L : m.layers()) {
        n += 2 * align_up((size_t)m.hp().d * 4 + kMatvecReadPad);
        n += padded_bytes(*L.attn_q) + padded_bytes(*L.attn_k) + padded_bytes(*L.attn_v) +
             padded_bytes(*L.attn_output) + padded_bytes(*L.ffn_gate) + padded_bytes(*L.ffn_up) +
             padded_bytes(*L.ffn_down);
    }
    return n;
}

size_t Forward::kv_row_bytes(const Mistral3Hparams& h) {
    return (size_t)h.n_layer * 2 * h.n_head_kv * h.head_dim * sizeof(_Float16);
}

size_t Forward::kv_row_bytes() const { return kv_row_bytes(h_); }

Forward::Forward(const Mistral3Model& m, int64_t max_ctx) : m_(m), h_(m.hp()), max_ctx_(max_ctx) {
    HIPCHECK(hipStreamCreate(&st_));
    fp8_on_ = device_supports_fp8() && env::integer("TONA_M3_FP8", 1) != 0 && (h_.d % 64 == 0) && (h_.d_ff % 64 == 0);
    fp8_out_ = fp8_on_ && env::integer("TONA_M3_FP8_OUT", 1) != 0;
    upload_weights();
    alloc_kv_and_scratch();
    HIPCHECK(hipStreamSynchronize(st_));
}

Forward::~Forward() {
    if (st_) (void)hipStreamSynchronize(st_);
    auto freep = [](auto*& p) {
        if (p) (void)hipFree(p), p = nullptr;
    };
    freep(w_arena_);
    freep(inv_freq_dev_);
    freep(kv_buf_);
    freep(x_);
    freep(xn_);
    freep(q_);
    freep(k_);
    freep(v_);
    freep(attn_o_);
    freep(g_);
    freep(u_);
    freep(act_);
    freep(logits_);
    freep(part_o_);
    freep(part_m_);
    freep(part_s_);
    freep(x16_);
    freep(x8_);
    freep(w8_);
    freep(sx_);
    freep(sw_);
    freep(xq_buf_);
    freep(xq_meta_);
    if (st_) (void)hipStreamDestroy(st_);
}

void Forward::upload_weights() {
    const size_t wb = weight_bytes(m_);
    w_arena_ = static_cast<uint8_t*>(alloc_dev(wb, vram_bytes_));
    size_t off = 0;
    out_norm_ = upload_f32(*m_.output_norm(), w_arena_, off, st_);
    lm_head_ = upload_w(*m_.output(), w_arena_, off, st_);
    layers_.resize(h_.n_layer);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        const Mistral3Layer& S = m_.layers()[l];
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
    const std::vector<double> inv = h_.yarn_inv_freqs();
    inv_freq_dev_ = static_cast<double*>(alloc_dev(inv.size() * sizeof(double), vram_bytes_));
    HIPCHECK(hipMemcpyAsync(inv_freq_dev_, inv.data(), inv.size() * sizeof(double), hipMemcpyHostToDevice, st_));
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
    const size_t T = kM3PrefillChunk;
    const size_t qd = (size_t)h_.n_head * h_.head_dim;
    const size_t kvd = (size_t)h_.n_head_kv * h_.head_dim;
    const size_t max_in = std::max<size_t>({h_.d, qd, h_.d_ff});
    const size_t max_out = std::max<size_t>({h_.d, qd, h_.d_ff});
    x_ = static_cast<float*>(alloc_dev(T * h_.d * 4, vram_bytes_));
    xn_ = static_cast<float*>(alloc_dev(T * h_.d * 4, vram_bytes_));
    q_ = static_cast<float*>(alloc_dev(T * qd * 4, vram_bytes_));
    k_ = static_cast<float*>(alloc_dev(T * kvd * 4, vram_bytes_));
    v_ = static_cast<float*>(alloc_dev(T * kvd * 4, vram_bytes_));
    attn_o_ = static_cast<float*>(alloc_dev(qd * 4, vram_bytes_));
    g_ = static_cast<float*>(alloc_dev(T * h_.d_ff * 4, vram_bytes_));
    u_ = static_cast<float*>(alloc_dev(T * h_.d_ff * 4, vram_bytes_));
    act_ = static_cast<float*>(alloc_dev(h_.d_ff * 4, vram_bytes_));
    logits_ = static_cast<float*>(alloc_dev((size_t)h_.vocab * 4, vram_bytes_));
    part_o_ = static_cast<float*>(alloc_dev((size_t)h_.n_head * kM3AttnSplits * h_.head_dim * 4, vram_bytes_));
    part_m_ = static_cast<float*>(alloc_dev((size_t)h_.n_head * kM3AttnSplits * 4, vram_bytes_));
    part_s_ = static_cast<float*>(alloc_dev((size_t)h_.n_head * kM3AttnSplits * 4, vram_bytes_));
    x16_ = static_cast<_Float16*>(alloc_dev(T * max_in * sizeof(_Float16), vram_bytes_));
    if (fp8_on_) {
        w8_bytes_ = 80ULL * 1024 * 1024;  // 80 MB: holds 16384x5120 gate/up or 5120x16384 down in one unsliced launch
        x8_ = static_cast<uint8_t*>(alloc_dev(T * max_in, vram_bytes_));
        sx_ = static_cast<float*>(alloc_dev(T * sizeof(float), vram_bytes_));
        w8_ = static_cast<uint8_t*>(alloc_dev(w8_bytes_, vram_bytes_));
        sw_ = static_cast<float*>(alloc_dev(max_out * sizeof(float), vram_bytes_));
    }
    xq_buf_ = static_cast<int8_t*>(alloc_dev(max_in, vram_bytes_));
    xq_meta_ = static_cast<Q8Meta*>(alloc_dev((max_in / 32 + 1) * sizeof(Q8Meta), vram_bytes_));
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

void Forward::proj_prefill(const WeightView& w, float* y, int nt, bool allow_fp8) const {
    if (allow_fp8 && fp8_on_ && (w.in % 64 == 0) && (w.out >= 512))
        proj_fp8_prequant(w, y, nt);
    else
        proj_wide(w, x16_, y, nt);
}

void Forward::run_narrow(const int32_t* tokens, int n, int n_logits, float* logits_out) {
    const int d = (int)h_.d, ff = (int)h_.d_ff, nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim;
    for (int t = 0; t < n; ++t) {
        const std::vector<float> emb = ref::dequant(*m_.tok_embd(), tokens[t], h_.d);
        HIPCHECK(hipMemcpyAsync(x_, emb.data(), (size_t)d * 4, hipMemcpyHostToDevice, st_));
        const int64_t cur_pos = pos_ + t;
        const int splits = (cur_pos + 1 >= 256) ? kM3AttnSplits : 1;
        for (uint32_t l = 0; l < h_.n_layer; ++l) {
            const LayerWeights& L = layers_[l];
            launch_rmsnorm({x_, L.attn_norm, xn_, nullptr, d, 1, h_.rms_eps}, st_);
            quantize_q8(xn_, d, {xq_buf_, xq_meta_}, st_);
            mv(L.q, xn_, q_, true);
            mv(L.k, xn_, k_, true);
            mv(L.v, xn_, v_, true);
            launch_rope_kv({q_, k_, v_, kc_[l], vc_[l], inv_freq_dev_, nh, nkv, hd, (int)h_.n_rot, 1, cur_pos,
                            (int64_t)h_.yarn_orig_ctx, h_.attn_temp_scale},
                           st_);
            launch_attn_decode(
                {q_, kc_[l], vc_[l], part_o_, part_m_, part_s_, attn_o_, nullptr, nh, nkv, hd, 1, splits, cur_pos},
                st_);
            quantize_q8(attn_o_, (int64_t)nh * hd, {xq_buf_, xq_meta_}, st_);
            mv(L.o, attn_o_, xn_, true);
            launch_add(x_, xn_, d, st_);

            launch_rmsnorm({x_, L.ffn_norm, xn_, nullptr, d, 1, h_.rms_eps}, st_);
            quantize_q8(xn_, d, {xq_buf_, xq_meta_}, st_);
            mv(L.gate, xn_, g_, true);
            mv(L.up, xn_, u_, true);
            launch_swiglu(g_, u_, act_, nullptr, ff, st_);
            quantize_q8(act_, ff, {xq_buf_, xq_meta_}, st_);
            mv(L.down, act_, xn_, true);
            launch_add(x_, xn_, d, st_);
        }
        if (t >= n - n_logits) {
            launch_rmsnorm({x_, out_norm_, xn_, nullptr, d, 1, h_.rms_eps}, st_);
            quantize_q8(xn_, d, {xq_buf_, xq_meta_}, st_);
            mv(lm_head_, xn_, logits_, true);
            float* dst = logits_out + (size_t)(t - (n - n_logits)) * h_.vocab;
            HIPCHECK(hipMemcpyAsync(dst, logits_, (size_t)h_.vocab * 4, hipMemcpyDeviceToHost, st_));
        }
    }
    pos_ += n;
    if (n_logits > 0) HIPCHECK(hipStreamSynchronize(st_));
}

void Forward::run_wide_layer(uint32_t l, int n) {
    const int d = (int)h_.d, ff = (int)h_.d_ff, nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim;
    const int qd = nh * hd;
    const LayerWeights& L = layers_[l];
    _Float16* const y16 = fp8_on_ ? nullptr : x16_;
    uint8_t* const y8 = fp8_on_ ? x8_ : nullptr;
    float* const ys = fp8_on_ ? sx_ : nullptr;
    launch_add_rmsnorm_fp8({x_, l > 0 ? xn_ : nullptr, L.attn_norm, y16, y8, ys, d, n, h_.rms_eps}, st_);
    proj_prefill(L.q, q_, n, true);
    proj_prefill(L.k, k_, n, true);
    proj_prefill(L.v, v_, n, true);
    launch_rope_kv({q_, k_, v_, kc_[l], vc_[l], inv_freq_dev_, nh, nkv, hd, (int)h_.n_rot, n, pos_,
                    (int64_t)h_.yarn_orig_ctx, h_.attn_temp_scale},
                   st_);
    launch_attn_prefill({q_, kc_[l], vc_[l], nullptr, nullptr, nullptr, nullptr, x16_, nh, nkv, hd, n, 1, pos_}, st_);
    if (fp8_out_ && (qd % 64 == 0)) {
        to_fp8_rows({x16_, qd, n, qd, x8_, qd, sx_}, st_);
        proj_fp8_prequant(L.o, xn_, n);
    } else {
        proj_wide(L.o, x16_, xn_, n);
    }
    launch_add_rmsnorm_fp8({x_, xn_, L.ffn_norm, y16, y8, ys, d, n, h_.rms_eps}, st_);
    proj_prefill(L.gate, g_, n, true);
    proj_prefill(L.up, u_, n, true);
    const bool down_fp8 = fp8_out_ && (ff % 64 == 0);
    launch_swiglu_fp8({g_, u_, down_fp8 ? nullptr : x16_, down_fp8 ? x8_ : nullptr, down_fp8 ? sx_ : nullptr, n, ff},
                      st_);
    proj_prefill(L.down, xn_, n, down_fp8);
}

void Forward::run_wide(const int32_t* tokens, int n, int n_logits, float* logits_out) {
    const int d = (int)h_.d;
    host_emb_.resize((size_t)n * d);
    for (int t = 0; t < n; ++t) {
        const std::vector<float> e = ref::dequant(*m_.tok_embd(), tokens[t], h_.d);
        std::memcpy(host_emb_.data() + (size_t)t * d, e.data(), (size_t)d * 4);
    }
    HIPCHECK(hipMemcpyAsync(x_, host_emb_.data(), host_emb_.size() * 4, hipMemcpyHostToDevice, st_));
    for (uint32_t l = 0; l < h_.n_layer; ++l) run_wide_layer(l, n);
    launch_add(x_, xn_, (int64_t)n * d, st_);
    for (int t = n - n_logits; t < n; ++t) {
        launch_rmsnorm({x_ + (size_t)t * d, out_norm_, xn_, nullptr, d, 1, h_.rms_eps}, st_);
        quantize_q8(xn_, d, {xq_buf_, xq_meta_}, st_);
        mv(lm_head_, xn_, logits_, true);
        float* dst = logits_out + (size_t)(t - (n - n_logits)) * h_.vocab;
        HIPCHECK(hipMemcpyAsync(dst, logits_, (size_t)h_.vocab * 4, hipMemcpyDeviceToHost, st_));
    }
    pos_ += n;
    if (n_logits > 0) HIPCHECK(hipStreamSynchronize(st_));
}

void Forward::run(const int32_t* tokens, int n, int n_logits, float* logits_out) {
    if (n <= 0) return;
    if (pos_ + n > max_ctx_) throw std::runtime_error("HIP mistral3: context length exceeded");
    const bool wide_ok = n >= 16 && (h_.d % 32 == 0) && (h_.d_ff % 32 == 0) && ((h_.n_head * h_.head_dim) % 32 == 0);
    if (!wide_ok) {
        run_narrow(tokens, n, n_logits, logits_out);
        return;
    }
    for (int off = 0; off < n; off += kM3PrefillChunk) {
        const int c = std::min(kM3PrefillChunk, n - off);
        const int rem_after = n - (off + c);
        const int nl = std::max(0, std::min(c, n_logits - rem_after));
        float* out = nl > 0 ? logits_out + (size_t)(n_logits - rem_after - nl) * h_.vocab : nullptr;
        run_wide(tokens + off, c, nl, out);
    }
}

void Forward::export_kv(uint8_t* dst, int64_t n_pos) const {
    if (n_pos <= 0) return;
    HIPCHECK(hipStreamSynchronize(st_));
    const size_t row = (size_t)h_.n_head_kv * h_.head_dim * sizeof(_Float16);
    const size_t bytes = (size_t)n_pos * row;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        HIPCHECK(hipMemcpy(dst, kc_[l], bytes, hipMemcpyDeviceToHost));
        dst += bytes;
        HIPCHECK(hipMemcpy(dst, vc_[l], bytes, hipMemcpyDeviceToHost));
        dst += bytes;
    }
}

void Forward::import_kv(const uint8_t* src, int64_t n_pos) {
    if (n_pos <= 0) return;
    HIPCHECK(hipStreamSynchronize(st_));
    const size_t row = (size_t)h_.n_head_kv * h_.head_dim * sizeof(_Float16);
    const size_t bytes = (size_t)n_pos * row;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        HIPCHECK(hipMemcpy(kc_[l], src, bytes, hipMemcpyHostToDevice));
        src += bytes;
        HIPCHECK(hipMemcpy(vc_[l], src, bytes, hipMemcpyHostToDevice));
        src += bytes;
    }
}

}  // namespace tona::gpu::ministral3
