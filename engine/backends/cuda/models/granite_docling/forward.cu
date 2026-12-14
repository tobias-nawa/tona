// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/cuda/gemm/dense_gemm.h"
#include "backends/cuda/kernels/fp8_gemm.h"
#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/kernels/nh_fattn_128.h"
#include "backends/cuda/models/granite_docling/forward.h"
#include "backends/cuda/models/granite_docling/kernels.h"
#include "backends/cuda/models/granite_docling/vision_cuda.h"
#include "core/backend.h"
#include "gguf/quant.h"
#include "models/ref/ref_ops.h"

namespace tona::cuda::granite_docling {

namespace {

bool is_fp8_weight_type(uint32_t t) {
    return t == 1 || t == 8 || t == 12 || t == 13 || t == 14 || (t >= 16 && t <= 23) || t == 29 || t == 40 || t == 42;
}

bool hd64_gqa_supported(uint32_t nh, uint32_t nkv) {
    if (nkv == 0 || nh % nkv != 0) return false;
    const uint32_t g = nh / nkv;
    return g == 1 || g == 2 || g == 4 || g == 8;
}

WeightView upload_weight(const TensorInfo& t, uint8_t* arena_base, size_t& off, cudaStream_t st) {
    WeightView w;
    w.ptr = arena_base + off;
    w.type = t.type;
    w.in = static_cast<int>(t.dims[0]);
    w.out = static_cast<int>(t.dims[1]);
    w.row_bytes = static_cast<int64_t>(type_row_bytes(t.type, w.in));
    cuda_check(cudaMemcpyAsync(arena_base + off, t.data, t.bytes, cudaMemcpyHostToDevice, st), "upload weight");
    off += gd_align_up(t.bytes);
    return w;
}

const float* upload_norm(const TensorInfo& t, uint8_t* arena_base, size_t& off, cudaStream_t st) {
    const std::vector<float> f = ref::dequant(t, 0, static_cast<int64_t>(t.dims[0]));
    float* dst = reinterpret_cast<float*>(arena_base + off);
    cuda_check(cudaMemcpyAsync(dst, f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice, st), "upload norm");
    cuda_check(cudaStreamSynchronize(st), "upload norm sync");
    off += gd_align_up(f.size() * sizeof(float));
    return dst;
}

}  // namespace

Forward::Forward(const GraniteDoclingModel& m, int64_t max_ctx, int prefill_chunk, bool use_fp8, int attn_splits,
                 int wddm_flush_stride)
    : m_(m),
      h_(m.hp()),
      sc_(gd_scaling_params(h_)),
      max_ctx_(max_ctx),
      prefill_chunk_(prefill_chunk),
      use_fp8_(use_fp8),
      attn_splits_(std::clamp(attn_splits, 1, kAttnSplitsMax)),
      wddm_flush_stride_(std::max(0, wddm_flush_stride)) {
    gd_check_shapes(h_);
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
    vision_.reset();
    if (dec_graph_) cudaGraphExecDestroy(dec_graph_);
    if (st_) cudaStreamDestroy(st_);
}

size_t Forward::vram_bytes() const { return vram_bytes_ + (vision_ ? vision_->vram_bytes() : 0); }

bool Forward::set_image_rows(const backend::ImageRows* rows) {
    if (rows && rows->width != static_cast<int>(h_.d)) return false;
    image_rows_ = rows;
    return true;
}

void Forward::alloc_and_upload_weights() {
    const size_t wb = gd_decoder_weight_bytes(m_);
    weight_arena_.alloc(wb);
    uint8_t* base = weight_arena_.as<uint8_t>();
    size_t off = 0;
    q8_ok_ = (h_.d % 32 == 0) && (h_.d_ff % 32 == 0) && ((h_.n_head * h_.head_dim) % 32 == 0);
    const bool attn_wide_ok =
        (h_.head_dim == 128) || (h_.head_dim == 64 && hd64_gqa_supported(h_.n_head, h_.n_head_kv));
    wide_ok_ = q8_ok_ && attn_wide_ok;
    layers_.resize(h_.n_layer);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        const GraniteDoclingLayer& src = m_.layers()[l];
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
    }
    out_norm_ = upload_norm(*m_.output_norm(), base, off, st_);
    lm_head_ = upload_weight(*m_.output(), base, off, st_);
    vram_bytes_ += weight_arena_.bytes();

    const std::vector<double> inv = gd_build_inv_freq(h_.n_rot, h_.rope_base);
    inv_freq_dev_.alloc(inv.size() * sizeof(double));
    cuda_check(
        cudaMemcpyAsync(inv_freq_dev_.raw(), inv.data(), inv.size() * sizeof(double), cudaMemcpyHostToDevice, st_),
        "upload inv_freq");
    cuda_check(cudaStreamSynchronize(st_), "upload inv_freq sync");
    for (const TensorInfo& t : m_.gguf().tensors()) {
        if (&t != m_.tok_embd() && !t.name.starts_with("v.")) m_.gguf().drop(t);
    }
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
    alloc_dev(w_scratch_, max_w_elems * sizeof(__half));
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

void Forward::embed_token_into(int32_t token, float* dst) const {
    if (backend::is_virtual_token(token)) {
        const float* r = backend::image_row(image_rows_, token);
        for (uint32_t i = 0; i < h_.d; ++i) dst[i] = r[i] * sc_.embedding;
    } else {
        if (token < 0 || token >= static_cast<int32_t>(h_.vocab))
            throw std::runtime_error("CUDA granite_docling: token outside vocabulary");
        const std::vector<float> e = ref::dequant(*m_.tok_embd(), token, h_.d);
        for (uint32_t i = 0; i < h_.d; ++i) dst[i] = e[i] * sc_.embedding;
    }
}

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
        throw std::runtime_error("CUDA granite_docling: unsupported FP8 GEMM type " + std::to_string(w.type));
    }
    launch_fp8_gemm({x8, sx, w_scratch_.as<uint8_t>(), w_scale_.as<float>(), y, nt, w.out, w.in}, st_);
}

void Forward::proj_wide(const WeightView& w, float* y, int nt) {
    if (use_fp8_ && is_fp8_weight_type(w.type) && w.in >= 512 && fp8_dequant_k_valid(w.in) && w.out >= 512)
        gemm_wide_fp8(w, x8_.as<uint8_t>(), x_scale_.as<float>(), y, nt);
    else
        gemm_wide(w, x16_.as<__half>(), y, nt);
}

void Forward::emit_decode_layer(uint32_t l, int nb, const int64_t* pos_dev, int64_t pos0, const float* ds_host) {
    const int d = static_cast<int>(h_.d), ff = static_cast<int>(h_.d_ff);
    const int nh = static_cast<int>(h_.n_head), nkv = static_cast<int>(h_.n_head_kv);
    const int hd = static_cast<int>(h_.head_dim), nrot = static_cast<int>(h_.n_rot);
    float* xd = x_.as<float>();
    float* xnd = xn_.as<float>();
    int8_t* xqd = xq_.as<int8_t>();
    kern::Q8Meta* md = xq_meta_.as<kern::Q8Meta>();
    const LayerWeights& L = layers_[l];
    if (q8_ok_)
        kern::launch_rmsnorm_q8({xd, L.attn_norm, xnd, xqd, md, d, h_.rms_eps}, nb, st_);
    else
        launch_rmsnorm({xd, L.attn_norm, nullptr, xnd, d, nb, h_.rms_eps}, st_);
    mv(L.q, xnd, q_.as<float>(), nb);
    mv(L.k, xnd, k_.as<float>(), nb);
    mv(L.v, xnd, v_.as<float>(), nb);
    launch_rope_kv({q_.as<float>(), k_.as<float>(), v_.as<float>(), kc_[l], vc_[l], inv_freq_dev_.as<double>(), pos_dev,
                    nh, nkv, hd, nrot, nb, pos0, 1.0f},
                   st_);
    launch_attn_decode({q_.as<float>(), kc_[l], vc_[l], part_o_.as<float>(), part_m_.as<float>(), part_s_.as<float>(),
                        attn_o_.as<float>(), pos_dev, nh, nkv, hd, nb, attn_splits_, pos0, sc_.attention},
                       st_);
    if (q8_ok_) kern::launch_quantize_q8(attn_o_.as<float>(), xqd, md, nh * hd, nb, st_);
    mv(L.o, attn_o_.as<float>(), xnd, nb);
    launch_scaled_add(xd, xnd, sc_.residual, static_cast<int64_t>(nb) * d, st_);
    if (q8_ok_)
        kern::launch_rmsnorm_q8({xd, L.ffn_norm, xnd, xqd, md, d, h_.rms_eps}, nb, st_);
    else
        launch_rmsnorm({xd, L.ffn_norm, nullptr, xnd, d, nb, h_.rms_eps}, st_);
    mv(L.gate, xnd, g_.as<float>(), nb);
    mv(L.up, xnd, u_.as<float>(), nb);
    launch_swiglu(g_.as<float>(), u_.as<float>(), act_.as<float>(), nullptr, static_cast<int64_t>(nb) * ff, st_);
    if (q8_ok_) kern::launch_quantize_q8(act_.as<float>(), xqd, md, ff, nb, st_);
    mv(L.down, act_.as<float>(), xnd, nb);
    launch_scaled_add(xd, xnd, sc_.residual, static_cast<int64_t>(nb) * d, st_);
    if (ds_host != nullptr) {
        cuda_check(cudaMemcpyAsync(xnd, ds_host, static_cast<size_t>(d) * sizeof(float), cudaMemcpyHostToDevice, st_),
                   "copy ds");
        launch_scaled_add(xd, xnd, 1.0f, d, st_);
    }
}

void Forward::emit_decode_step(int nb, const int64_t* pos_dev, int64_t pos0, int n_logits) {
    for (uint32_t l = 0; l < h_.n_layer; ++l) emit_decode_layer(l, nb, pos_dev, pos0, nullptr);
    if (n_logits > 0) {
        const int d = static_cast<int>(h_.d);
        const float* tail_x = x_.as<float>() + static_cast<size_t>(nb - n_logits) * d;
        if (q8_ok_)
            kern::launch_rmsnorm_q8(
                {tail_x, out_norm_, xn_.as<float>(), xq_.as<int8_t>(), xq_meta_.as<kern::Q8Meta>(), d, h_.rms_eps},
                n_logits, st_);
        else
            launch_rmsnorm({tail_x, out_norm_, nullptr, xn_.as<float>(), d, n_logits, h_.rms_eps}, st_);
        mv(lm_head_, xn_.as<float>(), logits_.as<float>(), n_logits);
        if (sc_.inv_logits != 1.0f)
            launch_scale(logits_.as<float>(), sc_.inv_logits, static_cast<int64_t>(n_logits) * h_.vocab, st_);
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
    embed_token_into(tok, host_emb_.as<float>());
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
        for (int t = 0; t < c; ++t) embed_token_into(tokens[off + t], he + static_cast<size_t>(t) * h_.d);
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

void Forward::run_wide_attn(uint32_t l, int n) {
    const int d = static_cast<int>(h_.d), nh = static_cast<int>(h_.n_head), nkv = static_cast<int>(h_.n_head_kv);
    const int hd = static_cast<int>(h_.head_dim), nrot = static_cast<int>(h_.n_rot);
    const LayerWeights& L = layers_[l];
    __half* x16d = x16_.as<__half>();
    launch_rmsnorm({x_.as<float>(), L.attn_norm, x16d, nullptr, d, n, h_.rms_eps}, st_);
    if (use_fp8_) launch_f16_to_fp8_rows(x16d, x8_.as<uint8_t>(), x_scale_.as<float>(), n, d, st_);
    proj_wide(L.q, q_.as<float>(), n);
    proj_wide(L.k, k_.as<float>(), n);
    proj_wide(L.v, v_.as<float>(), n);
    // nh_fattn_128 bakes 1/sqrt(128) into Q; pre-scale Q by attention_multiplier * sqrt(128) so effective scale is
    // Granite's attention_multiplier.
    const float q_scale = (hd == 128) ? (sc_.attention * std::sqrt(128.0f)) : 1.0f;
    launch_rope_kv({q_.as<float>(), k_.as<float>(), v_.as<float>(), kc_[l], vc_[l], inv_freq_dev_.as<double>(), nullptr,
                    nh, nkv, hd, nrot, n, pos_, q_scale},
                   st_);
    if (hd == 128)
        kern::launch_gqa_prefill_tc_128(
            {q_.as<float>(), kc_[l], vc_[l], attn_o_.as<float>(), nh, nkv, hd, static_cast<int>(pos_), n}, st_);
    else
        launch_attn_prefill_hd64(
            {q_.as<float>(), kc_[l], vc_[l], attn_o_.as<float>(), nh, nkv, hd, n, pos_, sc_.attention}, st_);
    launch_f32_to_f16(attn_o_.as<float>(), x16d, static_cast<int64_t>(n) * nh * hd, st_);
    if (use_fp8_) launch_f16_to_fp8_rows(x16d, x8_.as<uint8_t>(), x_scale_.as<float>(), n, nh * hd, st_);
    proj_wide(L.o, xn_.as<float>(), n);
    launch_scaled_add(x_.as<float>(), xn_.as<float>(), sc_.residual, static_cast<int64_t>(n) * d, st_);
}

void Forward::run_wide_ffn(uint32_t l, int n) {
    const int d = static_cast<int>(h_.d), ff = static_cast<int>(h_.d_ff);
    const LayerWeights& L = layers_[l];
    __half* x16d = x16_.as<__half>();
    launch_rmsnorm({x_.as<float>(), L.ffn_norm, x16d, nullptr, d, n, h_.rms_eps}, st_);
    if (use_fp8_) launch_f16_to_fp8_rows(x16d, x8_.as<uint8_t>(), x_scale_.as<float>(), n, d, st_);
    proj_wide(L.gate, g_.as<float>(), n);
    proj_wide(L.up, u_.as<float>(), n);
    launch_swiglu(g_.as<float>(), u_.as<float>(), nullptr, x16d, static_cast<int64_t>(n) * ff, st_);
    if (use_fp8_) launch_f16_to_fp8_rows(x16d, x8_.as<uint8_t>(), x_scale_.as<float>(), n, ff, st_);
    proj_wide(L.down, xn_.as<float>(), n);
    launch_scaled_add(x_.as<float>(), xn_.as<float>(), sc_.residual, static_cast<int64_t>(n) * d, st_);
}

void Forward::run_wide_embedded(const float* host_emb, int n, int n_logits, float* logits_out,
                                const DeepStackView& ds) {
    const int d = static_cast<int>(h_.d);
    cuda_check(
        cudaMemcpyAsync(x_.raw(), host_emb, static_cast<size_t>(n) * d * sizeof(float), cudaMemcpyHostToDevice, st_),
        "copy wide emb");
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        run_wide_attn(l, n);
        run_wide_ffn(l, n);
        if (ds.layers && ds.img_slot && l < ds.layers->size() && (*ds.layers)[l] != nullptr)
            launch_deepstack_add(x_.as<float>(), (*ds.layers)[l], ds.img_slot, n, d, st_);
        if (wddm_flush_stride_ > 0 && n >= 512 && ((l + 1) % static_cast<uint32_t>(wddm_flush_stride_) == 0) &&
            (l + 1 < h_.n_layer)) {
            cuda_check(cudaStreamSynchronize(st_), "gd wddm flush");
        }
    }
    for (int t = n - n_logits; t < n; ++t) {
        kern::launch_rmsnorm_q8({x_.as<float>() + static_cast<size_t>(t) * d, out_norm_, xn_.as<float>(),
                                 xq_.as<int8_t>(), xq_meta_.as<kern::Q8Meta>(), d, h_.rms_eps},
                                1, st_);
        mv(lm_head_, xn_.as<float>(), logits_.as<float>(), 1);
        if (sc_.inv_logits != 1.0f) launch_scale(logits_.as<float>(), sc_.inv_logits, h_.vocab, st_);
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
    if (pos_ + n > max_ctx_) throw std::runtime_error("CUDA granite_docling: context length exceeded");
    if (!wide_ok_ || n < 16) {
        run_narrow_batch(tokens, n, n_logits, logits_out);
        return;
    }
    for (int off = 0; off < n; off += prefill_chunk_) {
        const int c = std::min(prefill_chunk_, n - off);
        const int rem_after = n - (off + c);
        const int nl = std::max(0, std::min(c, n_logits - rem_after));
        float* out = nl > 0 ? logits_out + static_cast<size_t>(n_logits - rem_after - nl) * h_.vocab : nullptr;
        float* he = host_emb_.as<float>();
        for (int t = 0; t < c; ++t) embed_token_into(tokens[off + t], he + static_cast<size_t>(t) * h_.d);
        run_wide_embedded(he, c, nl, out, {});
    }
}

}  // namespace tona::cuda::granite_docling
