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

size_t align_up(size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

size_t padded_bytes(const TensorInfo& t) { return align_up(t.bytes + kMatvecReadPad); }

void* alloc_dev(size_t bytes, size_t& total) {
    void* p = nullptr;
    HIPCHECK(hipMalloc(&p, std::max<size_t>(bytes, 16)));
    total += bytes;
    return p;
}

WeightView upload_raw(const TensorInfo& t, uint8_t* dst, hipStream_t st) {
    HIPCHECK(hipMemcpyAsync(dst, t.data, t.bytes, hipMemcpyHostToDevice, st));
    const int64_t in = (int64_t)t.dims[0];
    const int64_t out = (int64_t)t.dims[1];
    return {dst, t.type, in, out, (int64_t)(t.bytes / (size_t)out)};
}

WeightView upload_w(const TensorInfo& t, uint8_t* arena, size_t& off, hipStream_t st) {
    const WeightView w = upload_raw(t, arena + off, st);
    off += padded_bytes(t);
    return w;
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

// Upload Q, K, V back-to-back when they share quantization type so decode can run them in one matvec launch.
void upload_qkv(const Mistral3Layer& S, LayerWeights& D, uint8_t* arena, size_t& off, hipStream_t st) {
    const bool qk_same = S.attn_q->type == S.attn_k->type;
    const bool qkv_same = qk_same && S.attn_k->type == S.attn_v->type;
    if (qkv_same) {
        uint8_t* base = arena + off;
        D.q = upload_raw(*S.attn_q, base, st);
        D.k = upload_raw(*S.attn_k, base + S.attn_q->bytes, st);
        D.v = upload_raw(*S.attn_v, base + S.attn_q->bytes + S.attn_k->bytes, st);
        D.qkv = {base, D.q.type, D.q.in, D.q.out + D.k.out + D.v.out, D.q.row_bytes};
        off += align_up(S.attn_q->bytes + S.attn_k->bytes + S.attn_v->bytes + kMatvecReadPad);
    } else if (qk_same) {
        uint8_t* base = arena + off;
        D.q = upload_raw(*S.attn_q, base, st);
        D.k = upload_raw(*S.attn_k, base + S.attn_q->bytes, st);
        D.qk = {base, D.q.type, D.q.in, D.q.out + D.k.out, D.q.row_bytes};
        off += align_up(S.attn_q->bytes + S.attn_k->bytes + kMatvecReadPad);
        D.v = upload_w(*S.attn_v, arena, off, st);
    } else {
        D.q = upload_w(*S.attn_q, arena, off, st);
        D.k = upload_w(*S.attn_k, arena, off, st);
        D.v = upload_w(*S.attn_v, arena, off, st);
    }
}

void upload_gate_up(const Mistral3Layer& S, LayerWeights& D, uint8_t* arena, size_t& off, hipStream_t st) {
    if (S.ffn_gate->type == S.ffn_up->type) {
        uint8_t* base = arena + off;
        D.gate = upload_raw(*S.ffn_gate, base, st);
        D.up = upload_raw(*S.ffn_up, base + S.ffn_gate->bytes, st);
        D.gate_up = {base, D.gate.type, D.gate.in, D.gate.out + D.up.out, D.gate.row_bytes};
        off += align_up(S.ffn_gate->bytes + S.ffn_up->bytes + kMatvecReadPad);
    } else {
        D.gate = upload_w(*S.ffn_gate, arena, off, st);
        D.up = upload_w(*S.ffn_up, arena, off, st);
    }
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
    use_graph_ = !env::flag("TONA_M3_NO_GRAPH") && (h_.d % 32 == 0) && (h_.d_ff % 32 == 0) &&
                 ((h_.n_head * h_.head_dim) % 32 == 0);
    HIPCHECK(hipStreamCreate(&st_));
    upload_weights();
    alloc_kv_and_scratch();
    HIPCHECK(hipStreamSynchronize(st_));
}

Forward::~Forward() {
    if (st_) (void)hipStreamSynchronize(st_);
    for (hipGraphExec_t& ge : graph_exec_)
        if (ge) (void)hipGraphExecDestroy(ge), ge = nullptr;
    auto freep = [](auto*& p) {
        if (p) (void)hipFree(p), p = nullptr;
    };
    freep(w_arena_);
    freep(inv_freq_dev_);
    freep(pos_dev_);
    freep(kv_buf_);
    freep(x_);
    freep(xn_);
    freep(qkv_);
    freep(attn_o_);
    freep(gu_);
    freep(act_);
    freep(logits_);
    freep(part_o_);
    freep(part_m_);
    freep(part_s_);
    freep(x16_);
    freep(xq_buf_);
    freep(xq_meta_);
    if (host_emb_pin_) (void)hipHostFree(host_emb_pin_), host_emb_pin_ = nullptr;
    if (host_pos_pin_) (void)hipHostFree(host_pos_pin_), host_pos_pin_ = nullptr;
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
        upload_qkv(S, D, w_arena_, off, st_);
        D.o = upload_w(*S.attn_output, w_arena_, off, st_);
        D.ffn_norm = upload_f32(*S.ffn_norm, w_arena_, off, st_);
        upload_gate_up(S, D, w_arena_, off, st_);
        D.down = upload_w(*S.ffn_down, w_arena_, off, st_);
    }
    const std::vector<double> inv = h_.yarn_inv_freqs();
    inv_freq_dev_ = static_cast<double*>(alloc_dev(inv.size() * sizeof(double), vram_bytes_));
    HIPCHECK(hipMemcpyAsync(inv_freq_dev_, inv.data(), inv.size() * sizeof(double), hipMemcpyHostToDevice, st_));
    pos_dev_ = static_cast<int64_t*>(alloc_dev(sizeof(int64_t), vram_bytes_));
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
    x_ = static_cast<float*>(alloc_dev(T * h_.d * 4, vram_bytes_));
    xn_ = static_cast<float*>(alloc_dev(T * h_.d * 4, vram_bytes_));
    // Contiguous [q, k, v] slice for decode (size T*(qd + 2*kvd) also holds wide q_, k_, v_ separately).
    qkv_ = static_cast<float*>(alloc_dev(T * (qd + 2 * kvd) * 4, vram_bytes_));
    q_ = qkv_;
    k_ = qkv_ + T * qd;
    v_ = k_ + T * kvd;
    attn_o_ = static_cast<float*>(alloc_dev(T * qd * 4, vram_bytes_));
    gu_ = static_cast<float*>(alloc_dev(T * 2 * h_.d_ff * 4, vram_bytes_));
    g_ = gu_;
    u_ = gu_ + T * h_.d_ff;
    act_ = static_cast<float*>(alloc_dev(T * h_.d_ff * 4, vram_bytes_));
    logits_ = static_cast<float*>(alloc_dev((size_t)h_.vocab * 4, vram_bytes_));
    part_o_ = static_cast<float*>(alloc_dev((size_t)h_.n_head * kM3AttnSplits * h_.head_dim * 4, vram_bytes_));
    part_m_ = static_cast<float*>(alloc_dev((size_t)h_.n_head * kM3AttnSplits * 4, vram_bytes_));
    part_s_ = static_cast<float*>(alloc_dev((size_t)h_.n_head * kM3AttnSplits * 4, vram_bytes_));
    x16_ = static_cast<_Float16*>(alloc_dev(T * max_in * sizeof(_Float16), vram_bytes_));
    xq_buf_ = static_cast<int8_t*>(alloc_dev(max_in, vram_bytes_));
    xq_meta_ = static_cast<Q8Meta*>(alloc_dev((max_in / 32 + 1) * sizeof(Q8Meta), vram_bytes_));
    HIPCHECK(hipHostMalloc(&host_emb_pin_, (size_t)h_.d * sizeof(float)));
    HIPCHECK(hipHostMalloc(&host_pos_pin_, sizeof(int64_t)));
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

void Forward::emit_decode_attn(const LayerWeights& L, size_t l, bool fused_prev_add, int splits, const int64_t* pos_dev,
                               int64_t cur_pos) const {
    const int d = (int)h_.d, nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim;
    const int64_t qd = (int64_t)nh * hd, kvd = (int64_t)nkv * hd;
    const bool q8_d = (d % 32 == 0), q8_o = (qd % 32 == 0);
    const bool need_xn =
        !matvec_q8_supported(L.q.type) || !matvec_q8_supported(L.k.type) || !matvec_q8_supported(L.v.type);
    if (q8_d) {
        launch_rmsnorm_q8({x_, fused_prev_add ? xn_ : nullptr, L.attn_norm, need_xn ? xn_ : nullptr, xq_buf_, xq_meta_,
                           d, h_.rms_eps},
                          st_);
    } else {
        if (fused_prev_add) launch_add(x_, xn_, d, st_);
        launch_rmsnorm({x_, L.attn_norm, xn_, nullptr, d, 1, h_.rms_eps}, st_);
        quantize_q8(xn_, d, {xq_buf_, xq_meta_}, st_);
    }
    float *dq = qkv_, *dk = qkv_ + qd, *dv = dk + kvd;
    if (L.qkv.ptr) {
        mv(L.qkv, xn_, dq, true);
    } else if (L.qk.ptr) {
        mv(L.qk, xn_, dq, true);
        mv(L.v, xn_, dv, true);
    } else {
        mv(L.q, xn_, dq, true);
        mv(L.k, xn_, dk, true);
        mv(L.v, xn_, dv, true);
    }
    launch_rope_kv({dq, dk, dv, kc_[l], vc_[l], inv_freq_dev_, pos_dev, nh, nkv, hd, (int)h_.n_rot, 1, cur_pos,
                    (int64_t)h_.yarn_orig_ctx, h_.attn_temp_scale},
                   st_);
    const bool o_q8 = q8_o && matvec_q8_supported(L.o.type);
    launch_attn_decode({dq, kc_[l], vc_[l], part_o_, part_m_, part_s_, o_q8 ? nullptr : attn_o_, nullptr,
                        o_q8 ? xq_buf_ : nullptr, o_q8 ? xq_meta_ : nullptr, pos_dev, nh, nkv, hd, 1, splits, cur_pos},
                       st_);
    if (!o_q8 && q8_o) quantize_q8(attn_o_, qd, {xq_buf_, xq_meta_}, st_);
    mv(L.o, attn_o_, xn_, o_q8);
}

void Forward::emit_decode_ffn(const LayerWeights& L) const {
    const int d = (int)h_.d, ff = (int)h_.d_ff;
    const bool q8_d = (d % 32 == 0), q8_ff = (ff % 32 == 0);
    const bool need_xn = !matvec_q8_supported(L.gate.type) || !matvec_q8_supported(L.up.type);
    if (q8_d) {
        launch_rmsnorm_q8({x_, xn_, L.ffn_norm, need_xn ? xn_ : nullptr, xq_buf_, xq_meta_, d, h_.rms_eps}, st_);
    } else {
        launch_add(x_, xn_, d, st_);
        launch_rmsnorm({x_, L.ffn_norm, xn_, nullptr, d, 1, h_.rms_eps}, st_);
        quantize_q8(xn_, d, {xq_buf_, xq_meta_}, st_);
    }
    float *dg = gu_, *du = gu_ + ff;
    if (L.gate_up.ptr) {
        mv(L.gate_up, xn_, dg, true);
    } else {
        mv(L.gate, xn_, dg, true);
        mv(L.up, xn_, du, true);
    }
    const bool down_q8 = q8_ff && matvec_q8_supported(L.down.type);
    if (down_q8) {
        launch_swiglu_q8(dg, du, nullptr, {xq_buf_, xq_meta_}, ff, st_);
    } else {
        launch_swiglu(dg, du, act_, nullptr, ff, st_);
        if (q8_ff) quantize_q8(act_, ff, {xq_buf_, xq_meta_}, st_);
    }
    mv(L.down, act_, xn_, down_q8);
}

void Forward::emit_decode_step(int splits, bool with_head, const int64_t* pos_dev, int64_t cur_pos) const {
    const int d = (int)h_.d;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        emit_decode_attn(layers_[l], l, l > 0, splits, pos_dev, cur_pos);
        emit_decode_ffn(layers_[l]);
    }
    if (!with_head) {
        launch_add(x_, xn_, d, st_);
        return;
    }
    const bool head_q8 = (d % 32 == 0) && matvec_q8_supported(lm_head_.type);
    if (d % 32 == 0) {
        launch_rmsnorm_q8({x_, xn_, out_norm_, head_q8 ? nullptr : xn_, xq_buf_, xq_meta_, d, h_.rms_eps}, st_);
    } else {
        launch_add(x_, xn_, d, st_);
        launch_rmsnorm({x_, out_norm_, xn_, nullptr, d, 1, h_.rms_eps}, st_);
        quantize_q8(xn_, d, {xq_buf_, xq_meta_}, st_);
    }
    mv(lm_head_, xn_, logits_, head_q8);
}

void Forward::ensure_graph(int idx, int splits) {
    if (graph_exec_[idx]) return;
    hipGraph_t g = nullptr;
    HIPCHECK(hipStreamBeginCapture(st_, hipStreamCaptureModeThreadLocal));
    emit_decode_step(splits, true, pos_dev_, 0);
    HIPCHECK(hipStreamEndCapture(st_, &g));
    HIPCHECK(hipGraphInstantiate(&graph_exec_[idx], g, nullptr, nullptr, 0));
    HIPCHECK(hipGraphDestroy(g));
}

void Forward::upload_token_emb(int32_t tok, bool single) {
    const std::vector<float> emb = ref::dequant(*m_.tok_embd(), tok, h_.d);
    const size_t bytes = (size_t)h_.d * sizeof(float);
    if (!single) {
        HIPCHECK(hipMemcpy(x_, emb.data(), bytes, hipMemcpyHostToDevice));
        return;
    }
    std::memcpy(host_emb_pin_, emb.data(), bytes);
    HIPCHECK(hipMemcpyAsync(x_, host_emb_pin_, bytes, hipMemcpyHostToDevice, st_));
}

void Forward::launch_graph_step(int idx, int splits, int64_t cur_pos, bool single) {
    if (!single) HIPCHECK(hipStreamSynchronize(st_));
    *host_pos_pin_ = cur_pos;
    HIPCHECK(hipMemcpyAsync(pos_dev_, host_pos_pin_, sizeof(int64_t), hipMemcpyHostToDevice, st_));
    ensure_graph(idx, splits);
    HIPCHECK(hipGraphLaunch(graph_exec_[idx], st_));
}

void Forward::run_narrow(const int32_t* tokens, int n, int n_logits, float* logits_out) {
    for (int t = 0; t < n; ++t) {
        upload_token_emb(tokens[t], n == 1);
        const int64_t cur_pos = pos_ + t;
        const bool need_logits = t >= n - n_logits;
        const int idx = (cur_pos + 1 >= 256) ? 1 : 0;
        const int splits = idx ? kM3AttnSplits : 1;
        if (use_graph_ && need_logits && tables_warm_) {
            launch_graph_step(idx, splits, cur_pos, n == 1);
        } else {
            emit_decode_step(splits, need_logits, nullptr, cur_pos);
            if (need_logits) tables_warm_ = true;
        }
        if (need_logits) {
            float* dst = logits_out + (size_t)(t - (n - n_logits)) * h_.vocab;
            HIPCHECK(hipMemcpyAsync(dst, logits_, (size_t)h_.vocab * sizeof(float), hipMemcpyDeviceToHost, st_));
        }
    }
    pos_ += n;
    if (n_logits > 0) HIPCHECK(hipStreamSynchronize(st_));
}

void Forward::run_wide(const int32_t* tokens, int n, int n_logits, float* logits_out) {
    const int d = (int)h_.d, ff = (int)h_.d_ff, nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim;
    host_emb_.resize((size_t)n * d);
    for (int t = 0; t < n; ++t) {
        const std::vector<float> e = ref::dequant(*m_.tok_embd(), tokens[t], h_.d);
        std::memcpy(host_emb_.data() + (size_t)t * d, e.data(), (size_t)d * 4);
    }
    HIPCHECK(hipMemcpyAsync(x_, host_emb_.data(), host_emb_.size() * 4, hipMemcpyHostToDevice, st_));
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        const LayerWeights& L = layers_[l];
        launch_rmsnorm({x_, L.attn_norm, xn_, x16_, d, n, h_.rms_eps}, st_);
        proj_wide(L.q, x16_, q_, n);
        proj_wide(L.k, x16_, k_, n);
        proj_wide(L.v, x16_, v_, n);
        launch_rope_kv({q_, k_, v_, kc_[l], vc_[l], inv_freq_dev_, nullptr, nh, nkv, hd, (int)h_.n_rot, n, pos_,
                        (int64_t)h_.yarn_orig_ctx, h_.attn_temp_scale},
                       st_);
        launch_attn_prefill({q_, kc_[l], vc_[l], nullptr, nullptr, nullptr, attn_o_, x16_, nullptr, nullptr, nullptr,
                             nh, nkv, hd, n, 1, pos_},
                            st_);
        proj_wide(L.o, x16_, xn_, n);
        launch_add(x_, xn_, (int64_t)n * d, st_);

        launch_rmsnorm({x_, L.ffn_norm, xn_, x16_, d, n, h_.rms_eps}, st_);
        if (L.gate_up.ptr) {
            proj_wide(L.gate_up, x16_, gu_, n);
            launch_swiglu_gu_wide(gu_, act_, x16_, n, ff, st_);
        } else {
            proj_wide(L.gate, x16_, g_, n);
            proj_wide(L.up, x16_, u_, n);
            launch_swiglu(g_, u_, act_, x16_, (int64_t)n * ff, st_);
        }
        proj_wide(L.down, x16_, xn_, n);
        launch_add(x_, xn_, (int64_t)n * d, st_);
    }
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
