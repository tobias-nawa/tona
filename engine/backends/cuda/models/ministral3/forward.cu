// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "backends/cuda/gemm/dense_gemm.h"
#include "backends/cuda/kernels/fp8_gemm.h"
#include "backends/cuda/kernels/ik_gemm.h"
#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/kernels/nh_fattn_128.h"
#include "backends/cuda/models/ministral3/forward.h"
#include "backends/cuda/models/ministral3/kernels.h"
#include "backends/cuda/models/ministral3/shape_check.h"
#include "core/backend.h"
#include "gguf/quant.h"
#include "models/ref/ref_ops.h"

namespace tona::cuda::ministral3 {

namespace {

size_t align256(size_t n) { return (n + 255u) & ~size_t{255}; }

size_t tensor_arena_bytes(const TensorInfo& t, bool as_f32_1d) {
    return align256(as_f32_1d ? static_cast<size_t>(t.dims[0]) * sizeof(float) : t.bytes);
}

void dequant_token_row(const TensorInfo& emb, uint32_t vocab, uint32_t d, int32_t tok, float* dst) {
    if (tok < 0 || tok >= static_cast<int32_t>(vocab))
        throw std::runtime_error("CUDA mistral3: token outside vocabulary");
    const std::vector<float> e = ref::dequant(emb, tok, d);
    std::memcpy(dst, e.data(), static_cast<size_t>(d) * sizeof(float));
}

WeightView upload_weight(const TensorInfo& t, uint8_t* arena_base, size_t& off, cudaStream_t st) {
    WeightView w;
    w.ptr = arena_base + off;
    w.type = t.type;
    w.in = static_cast<int>(t.dims[0]);
    w.out = static_cast<int>(t.dims[1]);
    w.row_bytes = static_cast<int64_t>(type_row_bytes(t.type, w.in));
    cuda_check(cudaMemcpyAsync(arena_base + off, t.data, t.bytes, cudaMemcpyHostToDevice, st), "upload weight");
    off += align256(t.bytes);
    return w;
}

const float* upload_norm(const TensorInfo& t, uint8_t* arena_base, size_t& off, cudaStream_t st) {
    const std::vector<float> f = ref::dequant(t, 0, static_cast<int64_t>(t.dims[0]));
    float* dst = reinterpret_cast<float*>(arena_base + off);
    cuda_check(cudaMemcpyAsync(dst, f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice, st), "upload norm");
    cuda_check(cudaStreamSynchronize(st), "upload norm sync");
    off += align256(f.size() * sizeof(float));
    return dst;
}

}  // namespace

size_t Forward::kv_row_bytes(const Mistral3Hparams& h) {
    return static_cast<size_t>(h.n_layer) * 2 * h.n_head_kv * h.head_dim * sizeof(__half);
}

size_t Forward::weight_bytes(const Mistral3Model& m) {
    size_t total = tensor_arena_bytes(*m.output_norm(), true) + tensor_arena_bytes(*m.output(), false);
    for (const Mistral3Layer& L : m.layers()) {
        total += tensor_arena_bytes(*L.attn_norm, true) + tensor_arena_bytes(*L.ffn_norm, true);
        total += tensor_arena_bytes(*L.attn_q, false) + tensor_arena_bytes(*L.attn_k, false);
        total += tensor_arena_bytes(*L.attn_v, false) + tensor_arena_bytes(*L.attn_output, false);
        total += tensor_arena_bytes(*L.ffn_gate, false) + tensor_arena_bytes(*L.ffn_up, false);
        total += tensor_arena_bytes(*L.ffn_down, false);
    }
    return total;
}

Forward::Forward(const Mistral3Model& m, int64_t max_ctx, int prefill_chunk, bool use_fp8, int attn_splits,
                 int wddm_flush_stride)
    : m_(m),
      h_(m.hp()),
      max_ctx_(max_ctx),
      prefill_chunk_(prefill_chunk),
      use_fp8_(use_fp8 && fp8_dequant_k_valid(static_cast<int>(m.hp().d)) &&
               fp8_dequant_k_valid(static_cast<int>(m.hp().d_ff)) &&
               fp8_dequant_k_valid(static_cast<int>(m.hp().n_head * m.hp().head_dim))),
      attn_splits_(std::clamp(attn_splits, 1, kM3AttnSplitsMax)),
      wddm_flush_stride_(std::max(0, wddm_flush_stride)) {
    m3_check_shapes(h_);
    m3_check_weights(m_);
    try {
        cuda_check(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        alloc_and_upload_weights();
        alloc_buffers();
        cuda_check(cudaStreamSynchronize(st_), "init sync");
    } catch (...) {
        if (st_) {
            (void)cudaStreamSynchronize(st_);
            (void)cudaStreamDestroy(st_);
            st_ = nullptr;
        }
        throw;
    }
}

Forward::~Forward() {
    if (st_) (void)cudaStreamSynchronize(st_);
    if (dec_graph_) (void)cudaGraphExecDestroy(dec_graph_);
    if (st_) (void)cudaStreamDestroy(st_);
}

void Forward::alloc_and_upload_weights() {
    const size_t wb = weight_bytes(m_);
    weight_arena_.alloc(wb);
    uint8_t* base = weight_arena_.as<uint8_t>();
    size_t off = 0;
    wide_types_ok_ = (h_.head_dim == 128) && (h_.d % 32 == 0) && (h_.d_ff % 32 == 0);
    layers_.resize(h_.n_layer);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        const Mistral3Layer& src = m_.layers()[l];
        LayerWeights& dst = layers_[l];
        dst.attn_norm = upload_norm(*src.attn_norm, base, off, st_);
        dst.ffn_norm = upload_norm(*src.ffn_norm, base, off, st_);
        dst.q = upload_weight(*src.attn_q, base, off, st_);
        dst.k = upload_weight(*src.attn_k, base, off, st_);
        dst.v = upload_weight(*src.attn_v, base, off, st_);
        dst.o = upload_weight(*src.attn_output, base, off, st_);
        dst.gate = upload_weight(*src.ffn_gate, base, off, st_);
        dst.up = upload_weight(*src.ffn_up, base, off, st_);
        dst.down = upload_weight(*src.ffn_down, base, off, st_);
        wide_types_ok_ = wide_types_ok_ && ik_gemm_supported(dst.q.type) && ik_gemm_supported(dst.k.type) &&
                         ik_gemm_supported(dst.v.type) && ik_gemm_supported(dst.o.type) &&
                         ik_gemm_supported(dst.gate.type) && ik_gemm_supported(dst.up.type) &&
                         ik_gemm_supported(dst.down.type);
    }
    out_norm_ = upload_norm(*m_.output_norm(), base, off, st_);
    lm_head_ = upload_weight(*m_.output(), base, off, st_);
    cuda_check(cudaStreamSynchronize(st_), "upload weights sync");
    for (const TensorInfo& t : m_.gguf().tensors()) {
        if (&t != m_.tok_embd()) m_.gguf().drop(t);
    }
    vram_bytes_ += weight_arena_.bytes();

    const std::vector<double> inv = h_.yarn_inv_freqs();
    inv_freq_dev_.alloc(inv.size() * sizeof(double));
    cuda_check(
        cudaMemcpyAsync(inv_freq_dev_.raw(), inv.data(), inv.size() * sizeof(double), cudaMemcpyHostToDevice, st_),
        "upload inv_freq");
    cuda_check(cudaStreamSynchronize(st_), "upload inv_freq sync");
    vram_bytes_ += inv_freq_dev_.bytes();
}

void Forward::alloc_buffers() {
    const size_t kv_per_layer = static_cast<size_t>(max_ctx_) * h_.n_head_kv * h_.head_dim * sizeof(__half);
    kv_arena_.alloc(static_cast<size_t>(h_.n_layer) * 2 * kv_per_layer);
    vram_bytes_ += kv_arena_.bytes();
    kc_.resize(h_.n_layer);
    vc_.resize(h_.n_layer);
    uint8_t* kp = kv_arena_.as<uint8_t>();
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        kc_[l] = reinterpret_cast<__half*>(kp + static_cast<size_t>(l) * 2 * kv_per_layer);
        vc_[l] = reinterpret_cast<__half*>(kp + (static_cast<size_t>(l) * 2 + 1) * kv_per_layer);
    }

    const size_t nc = static_cast<size_t>(prefill_chunk_);
    const size_t qd = static_cast<size_t>(h_.n_head) * h_.head_dim;
    const size_t kvd = static_cast<size_t>(h_.n_head_kv) * h_.head_dim;
    const size_t max_in = std::max<size_t>({h_.d, h_.d_ff, qd});
    const size_t max_out = std::max<size_t>({h_.d, h_.d_ff, qd});
    const size_t max_w_elems = std::max<size_t>({static_cast<size_t>(h_.d_ff) * h_.d, qd * h_.d});
    auto alloc_dev = [&](DevBuf& b, size_t bytes) {
        b.alloc(bytes);
        vram_bytes_ += b.bytes();
    };
    alloc_dev(pos_dev_, sizeof(int64_t));
    alloc_dev(x_, nc * h_.d * sizeof(float));
    alloc_dev(xn_, nc * h_.d * sizeof(float));
    alloc_dev(q_, nc * qd * sizeof(float));
    alloc_dev(k_, nc * kvd * sizeof(float));
    alloc_dev(v_, nc * kvd * sizeof(float));
    alloc_dev(attn_o_, nc * qd * sizeof(float));
    alloc_dev(g_, nc * h_.d_ff * sizeof(float));
    alloc_dev(u_, nc * h_.d_ff * sizeof(float));
    alloc_dev(act_, nc * h_.d_ff * sizeof(float));
    alloc_dev(logits_, static_cast<size_t>(backend::BMAX) * h_.vocab * sizeof(float));
    alloc_dev(x16_, nc * max_in * sizeof(__half));
    alloc_dev(xq_, static_cast<size_t>(backend::BMAX) * max_in * sizeof(int8_t));
    alloc_dev(xq_meta_, static_cast<size_t>(backend::BMAX) * ((max_in + 31) / 32) * sizeof(kern::Q8Meta));
    alloc_dev(w_scratch_, max_w_elems * (use_fp8_ ? sizeof(uint8_t) : sizeof(__half)));
    if (use_fp8_) {
        alloc_dev(w_scale_, max_out * sizeof(float));
        alloc_dev(x8_, nc * max_in * sizeof(uint8_t));
        alloc_dev(x_scale_, nc * sizeof(float));
    }
    alloc_dev(part_o_, static_cast<size_t>(backend::BMAX) * h_.n_head * attn_splits_ * h_.head_dim * sizeof(float));
    alloc_dev(part_m_, static_cast<size_t>(backend::BMAX) * h_.n_head * attn_splits_ * sizeof(float));
    alloc_dev(part_s_, static_cast<size_t>(backend::BMAX) * h_.n_head * attn_splits_ * sizeof(float));

    host_emb_.alloc(nc * h_.d * sizeof(float));
    host_pos_.alloc(sizeof(int64_t));
    host_logits_.alloc(static_cast<size_t>(backend::BMAX) * h_.vocab * sizeof(float));
}

void Forward::reset() { pos_ = 0; }

void Forward::mv(const WeightView& w, const float* xf, float* y, int nb) {
    kern::MatvecArgs a{};
    a.w = w.ptr;
    a.xq = xq_.as<int8_t>();
    a.meta = xq_meta_.as<kern::Q8Meta>();
    a.xf = xf;
    a.y = y;
    a.row_bytes = w.row_bytes;
    a.k = w.in;
    a.out_rows = w.out;
    a.n_used = 1;
    a.nb = nb;
    a.x_div = 1;
    kern::launch_matvec(w.type, a, st_);
}

void Forward::gemm_wide(const WeightView& w, const __half* x16, float* y, int nt) {
    dense_gemm({w.type, w.ptr, w.row_bytes, w.out, w.in}, x16, y, nt, st_, w_scratch_.as<__half>());
}

void Forward::gemm_wide_fp8(const WeightView& w, const uint8_t* x8, const float* sx, float* y, int nt) {
    if (!launch_dequant_to_fp8(
            {w.type, w.ptr, w_scratch_.as<uint8_t>(), w_scale_.as<float>(), w.row_bytes, w.out, w.in}, st_)) {
        throw std::runtime_error("CUDA mistral3: unsupported FP8 GEMM type " + std::to_string(w.type));
    }
    launch_fp8_gemm({x8, sx, w_scratch_.as<uint8_t>(), w_scale_.as<float>(), y, nt, w.out, w.in}, st_);
}

void Forward::emit_norm_q8(const float* src, const float* w, int nb) {
    const int d = static_cast<int>(h_.d);
    if (m3_q8_aligned(d)) {
        kern::launch_rmsnorm_q8({src, w, xn_.as<float>(), xq_.as<int8_t>(), xq_meta_.as<kern::Q8Meta>(), d, h_.rms_eps},
                                nb, st_);
        return;
    }
    launch_rmsnorm_f16({src, w, nullptr, d, nb, h_.rms_eps, xn_.as<float>()}, st_);
}

void Forward::emit_add_norm_q8(float* res, const float* add, const float* w, int nb) {
    const int d = static_cast<int>(h_.d);
    if (m3_q8_aligned(d)) {
        kern::launch_rmsnorm_q8(
            {nullptr, w, xn_.as<float>(), xq_.as<int8_t>(), xq_meta_.as<kern::Q8Meta>(), d, h_.rms_eps, res, add}, nb,
            st_);
        return;
    }
    launch_add(res, add, static_cast<int64_t>(nb) * d, st_);
    launch_rmsnorm_f16({res, w, nullptr, d, nb, h_.rms_eps, xn_.as<float>()}, st_);
}

void Forward::emit_decode_step(int nb, const int64_t* pos_dev, int64_t pos0, int n_logits) {
    const int d = static_cast<int>(h_.d), ff = static_cast<int>(h_.d_ff);
    const int nh = static_cast<int>(h_.n_head), nkv = static_cast<int>(h_.n_head_kv);
    const int hd = static_cast<int>(h_.head_dim), nrot = static_cast<int>(h_.n_rot);
    float* xd = x_.as<float>();
    float* xnd = xn_.as<float>();
    int8_t* xqd = xq_.as<int8_t>();
    kern::Q8Meta* md = xq_meta_.as<kern::Q8Meta>();
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        const LayerWeights& L = layers_[l];
        emit_norm_q8(xd, L.attn_norm, nb);
        mv(L.q, xnd, q_.as<float>(), nb);
        mv(L.k, xnd, k_.as<float>(), nb);
        mv(L.v, xnd, v_.as<float>(), nb);
        launch_rope_kv(
            {q_.as<float>(), k_.as<float>(), v_.as<float>(), kc_[l], vc_[l], inv_freq_dev_.as<double>(), pos_dev, nh,
             nkv, hd, nrot, nb, pos0, static_cast<int64_t>(h_.yarn_orig_ctx), h_.attn_temp_scale},
            st_);
        launch_attn_decode({q_.as<float>(), kc_[l], vc_[l], part_o_.as<float>(), part_m_.as<float>(),
                            part_s_.as<float>(), attn_o_.as<float>(), pos_dev, nh, nkv, hd, nb, attn_splits_, pos0},
                           st_);
        kern::launch_quantize_q8(attn_o_.as<float>(), xqd, md, nh * hd, nb, st_);
        mv(L.o, attn_o_.as<float>(), xnd, nb);
        emit_add_norm_q8(xd, xnd, L.ffn_norm, nb);
        mv(L.gate, xnd, g_.as<float>(), nb);
        mv(L.up, xnd, u_.as<float>(), nb);
        launch_swiglu(g_.as<float>(), u_.as<float>(), act_.as<float>(), nullptr, static_cast<int64_t>(nb) * ff, st_);
        kern::launch_quantize_q8(act_.as<float>(), xqd, md, ff, nb, st_);
        mv(L.down, act_.as<float>(), xnd, nb);
        launch_add(xd, xnd, static_cast<int64_t>(nb) * d, st_);
    }
    if (n_logits > 0) {
        const float* tail_x = xd + static_cast<size_t>(nb - n_logits) * d;
        emit_norm_q8(tail_x, out_norm_, n_logits);
        mv(lm_head_, xnd, logits_.as<float>(), n_logits);
    }
}

void Forward::ensure_decode_graph() {
    if (dec_graph_) return;
    GraphHandle graph;
    {
        StreamCaptureGuard cap{st_, cudaStreamCaptureModeRelaxed};
        emit_decode_step(1, pos_dev_.as<int64_t>(), 0, 1);
        cap.end(graph);
    }
    cuda_check(cudaGraphInstantiate(&dec_graph_, graph.get(), nullptr, nullptr, 0), "graph instantiate");
}

void Forward::run_decode_one(int32_t tok, int n_logits, float* logits_out) {
    dequant_token_row(*m_.tok_embd(), h_.vocab, h_.d, tok, host_emb_.as<float>());
    *host_pos_.as<int64_t>() = pos_;
    cuda_check(cudaMemcpyAsync(x_.raw(), host_emb_.as<float>(), static_cast<size_t>(h_.d) * sizeof(float),
                               cudaMemcpyHostToDevice, st_),
               "copy emb");
    cuda_check(cudaMemcpyAsync(pos_dev_.raw(), host_pos_.as<int64_t>(), sizeof(int64_t), cudaMemcpyHostToDevice, st_),
               "copy pos");
    if (n_logits == 1) {
        ensure_decode_graph();
        cuda_check(cudaGraphLaunch(dec_graph_, st_), "graph launch");
        const size_t lb = static_cast<size_t>(h_.vocab) * sizeof(float);
        cuda_check(cudaMemcpyAsync(host_logits_.as<float>(), logits_.raw(), lb, cudaMemcpyDeviceToHost, st_),
                   "copy logits");
        cuda_check(cudaStreamSynchronize(st_), "decode sync");
        std::memcpy(logits_out, host_logits_.as<float>(), lb);
    } else {
        emit_decode_step(1, nullptr, pos_, 0);
        cuda_check(cudaStreamSynchronize(st_), "decode emb sync");
    }
    pos_ += 1;
}

void Forward::run_narrow_batch(const int32_t* tokens, int n, int n_logits, float* logits_out) {
    for (int off = 0; off < n; off += backend::BMAX) {
        const int c = std::min(backend::BMAX, n - off);
        const int rem_after = n - (off + c);
        const int nl = std::max(0, std::min(c, n_logits - rem_after));
        float* dst = nl > 0 ? logits_out + static_cast<size_t>(n_logits - rem_after - nl) * h_.vocab : nullptr;
        if (c == 1) {
            run_decode_one(tokens[off], nl, dst);
            continue;
        }
        float* he = host_emb_.as<float>();
        for (int t = 0; t < c; ++t) {
            dequant_token_row(*m_.tok_embd(), h_.vocab, h_.d, tokens[off + t], he + static_cast<size_t>(t) * h_.d);
        }
        cuda_check(
            cudaMemcpyAsync(x_.raw(), he, static_cast<size_t>(c) * h_.d * sizeof(float), cudaMemcpyHostToDevice, st_),
            "copy batch emb");
        emit_decode_step(c, nullptr, pos_, nl);
        if (nl > 0) {
            const size_t lb = static_cast<size_t>(nl) * h_.vocab * sizeof(float);
            cuda_check(cudaMemcpyAsync(host_logits_.as<float>(), logits_.raw(), lb, cudaMemcpyDeviceToHost, st_),
                       "copy batch logits");
            cuda_check(cudaStreamSynchronize(st_), "batch sync");
            std::memcpy(dst, host_logits_.as<float>(), lb);
        } else {
            cuda_check(cudaStreamSynchronize(st_), "batch emb sync");
        }
        pos_ += c;
    }
}

void Forward::run_wide(const int32_t* tokens, int n, int n_logits, float* logits_out) {
    const int d = static_cast<int>(h_.d), ff = static_cast<int>(h_.d_ff);
    const int nh = static_cast<int>(h_.n_head), nkv = static_cast<int>(h_.n_head_kv);
    const int hd = static_cast<int>(h_.head_dim), nrot = static_cast<int>(h_.n_rot);
    float* he = host_emb_.as<float>();
    for (int t = 0; t < n; ++t) {
        dequant_token_row(*m_.tok_embd(), h_.vocab, h_.d, tokens[t], he + static_cast<size_t>(t) * d);
    }
    cuda_check(cudaMemcpyAsync(x_.raw(), he, static_cast<size_t>(n) * d * sizeof(float), cudaMemcpyHostToDevice, st_),
               "copy wide emb");
    float* xd = x_.as<float>();
    float* xnd = xn_.as<float>();
    __half* x16d = x16_.as<__half>();
    uint8_t* x8d = use_fp8_ ? x8_.as<uint8_t>() : nullptr;
    float* sxd = use_fp8_ ? x_scale_.as<float>() : nullptr;
    auto proj = [&](const WeightView& w, float* y) {
        if (use_fp8_)
            gemm_wide_fp8(w, x8d, sxd, y, n);
        else
            gemm_wide(w, x16d, y, n);
    };
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        const LayerWeights& L = layers_[l];
        launch_rmsnorm_f16({xd, L.attn_norm, x16d, d, n, h_.rms_eps}, st_);
        if (use_fp8_) launch_f16_to_fp8_rows(x16d, x8d, sxd, n, d, st_);
        proj(L.q, q_.as<float>());
        proj(L.k, k_.as<float>());
        proj(L.v, v_.as<float>());
        launch_rope_kv(
            {q_.as<float>(), k_.as<float>(), v_.as<float>(), kc_[l], vc_[l], inv_freq_dev_.as<double>(), nullptr, nh,
             nkv, hd, nrot, n, pos_, static_cast<int64_t>(h_.yarn_orig_ctx), h_.attn_temp_scale},
            st_);
        kern::launch_gqa_prefill_tc_128(
            {q_.as<float>(), kc_[l], vc_[l], attn_o_.as<float>(), nh, nkv, hd, static_cast<int>(pos_), n}, st_);
        launch_f32_to_f16(attn_o_.as<float>(), x16d, static_cast<int64_t>(n) * nh * hd, st_);
        if (use_fp8_) launch_f16_to_fp8_rows(x16d, x8d, sxd, n, nh * hd, st_);
        proj(L.o, xnd);
        launch_add(xd, xnd, static_cast<int64_t>(n) * d, st_);

        launch_rmsnorm_f16({xd, L.ffn_norm, x16d, d, n, h_.rms_eps}, st_);
        if (use_fp8_) launch_f16_to_fp8_rows(x16d, x8d, sxd, n, d, st_);
        proj(L.gate, g_.as<float>());
        proj(L.up, u_.as<float>());
        launch_swiglu(g_.as<float>(), u_.as<float>(), nullptr, x16d, static_cast<int64_t>(n) * ff, st_);
        if (use_fp8_) launch_f16_to_fp8_rows(x16d, x8d, sxd, n, ff, st_);
        proj(L.down, xnd);
        launch_add(xd, xnd, static_cast<int64_t>(n) * d, st_);
        if (wddm_flush_stride_ > 0 && n >= 512 && ((l + 1) % static_cast<uint32_t>(wddm_flush_stride_) == 0) &&
            (l + 1 < h_.n_layer)) {
            cuda_check(cudaStreamSynchronize(st_), "m3 wddm flush");
        }
    }
    for (int t = n - n_logits; t < n; ++t) {
        emit_norm_q8(xd + static_cast<size_t>(t) * d, out_norm_, 1);
        mv(lm_head_, xnd, logits_.as<float>(), 1);
        float* dst = logits_out + static_cast<size_t>(t - (n - n_logits)) * h_.vocab;
        cuda_check(cudaMemcpyAsync(dst, logits_.raw(), static_cast<size_t>(h_.vocab) * sizeof(float),
                                   cudaMemcpyDeviceToHost, st_),
                   "copy wide logits");
    }
    pos_ += n;
    cuda_check(cudaStreamSynchronize(st_), "wide sync");
}

void Forward::run(const int32_t* tokens, int n, int n_logits, float* logits_out) {
    if (n <= 0) return;
    if (pos_ + n > max_ctx_) throw std::runtime_error("CUDA mistral3: context length exceeded");
    if (!wide_types_ok_ || n < 16) {
        run_narrow_batch(tokens, n, n_logits, logits_out);
        return;
    }
    for (int off = 0; off < n; off += prefill_chunk_) {
        const int c = std::min(prefill_chunk_, n - off);
        const int rem_after = n - (off + c);
        const int nl = std::max(0, std::min(c, n_logits - rem_after));
        float* out = nl > 0 ? logits_out + static_cast<size_t>(n_logits - rem_after - nl) * h_.vocab : nullptr;
        run_wide(tokens + off, c, nl, out);
    }
}

void Forward::export_kv(uint8_t* dst, int64_t n_pos) const {
    const size_t bytes = static_cast<size_t>(n_pos) * h_.n_head_kv * h_.head_dim * sizeof(__half);
    size_t off = 0;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        cuda_check(cudaMemcpyAsync(dst + off, kc_[l], bytes, cudaMemcpyDeviceToHost, st_), "export k");
        off += bytes;
        cuda_check(cudaMemcpyAsync(dst + off, vc_[l], bytes, cudaMemcpyDeviceToHost, st_), "export v");
        off += bytes;
    }
    cuda_check(cudaStreamSynchronize(st_), "export kv sync");
}

void Forward::import_kv(const uint8_t* src, int64_t n_pos) {
    const size_t bytes = static_cast<size_t>(n_pos) * h_.n_head_kv * h_.head_dim * sizeof(__half);
    size_t off = 0;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        cuda_check(cudaMemcpyAsync(kc_[l], src + off, bytes, cudaMemcpyHostToDevice, st_), "import k");
        off += bytes;
        cuda_check(cudaMemcpyAsync(vc_[l], src + off, bytes, cudaMemcpyHostToDevice, st_), "import v");
        off += bytes;
    }
    cuda_check(cudaStreamSynchronize(st_), "import kv sync");
}

}  // namespace tona::cuda::ministral3
