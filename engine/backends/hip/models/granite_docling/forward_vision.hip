// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Vision-integrated prefill (DeepStack residual injection) and KV stash/unstash for HIP Granite Docling V2.
#include <algorithm>
#include <stdexcept>
#include <vector>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/models/granite_docling/forward.h"
#include "backends/hip/models/granite_docling/kernels.h"
#include "backends/hip/models/granite_docling/vision_hip.h"

namespace tona::gpu::granite_docling {

namespace {

struct DeepStackDeviceBuf {
    std::vector<float*> layers;
    int32_t* img_slot = nullptr;

    ~DeepStackDeviceBuf() {
        for (float* p : layers)
            if (p) (void)hipFree(p);
        if (img_slot) (void)hipFree(img_slot);
    }
};

void upload_deepstack_buf(const std::vector<int32_t>& img_slot, const GraniteDoclingVisionOutput& vision,
                          DeepStackDeviceBuf& ds_buf, hipStream_t st) {
    HIPCHECK(hipMalloc(&ds_buf.img_slot, img_slot.size() * sizeof(int32_t)));
    HIPCHECK(
        hipMemcpyAsync(ds_buf.img_slot, img_slot.data(), img_slot.size() * sizeof(int32_t), hipMemcpyHostToDevice, st));
    ds_buf.layers.resize(vision.deepstack.size(), nullptr);
    for (size_t l = 0; l < vision.deepstack.size(); ++l) {
        const size_t bytes = vision.deepstack[l].size() * sizeof(float);
        HIPCHECK(hipMalloc(&ds_buf.layers[l], std::max<size_t>(bytes, 16)));
        HIPCHECK(hipMemcpyAsync(ds_buf.layers[l], vision.deepstack[l].data(), bytes, hipMemcpyHostToDevice, st));
    }
}

}  // namespace

GraniteDoclingVisionOutput Forward::encode_vision(const VisionTileInput& in) {
    if (!m_.has_vision_weights()) throw std::runtime_error("HIP granite_docling: model has no vision weights");
    if (!vision_) vision_ = std::make_unique<VisionForward>(m_.vision_weights(), h_.vision, st_.get());
    return vision_->encode(in);
}

void Forward::run_narrow_legacy(int64_t cur_pos, bool want_logits, const std::vector<const float*>* ds_host) {
    const int d = (int)h_.d, ff = (int)h_.d_ff, nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim;
    const int splits = attn_splits_;  // the same count as the graph decode step, whatever the position
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        const LayerWeights& L = layers_[l];
        launch_rmsnorm({x_.get(), L.attn_norm, xn_.get(), nullptr, d, 1, h_.rms_eps}, st_.get());
        const bool q8_a = maybe_quantize_q8(xn_.get(), d, {xq_buf_.get(), xq_meta_.get()}, st_.get());
        mv(L.q, xn_.get(), q_.get(), q8_a);
        mv(L.k, xn_.get(), k_.get(), q8_a);
        mv(L.v, xn_.get(), v_.get(), q8_a);
        launch_rope_kv(
            {q_.get(), k_.get(), v_.get(), kc_[l], vc_[l], inv_freq_dev_.get(), nh, nkv, hd, (int)h_.n_rot, 1, cur_pos},
            st_.get());
        launch_attn_decode({q_.get(), kc_[l], vc_[l], part_o_.get(), part_m_.get(), part_s_.get(), attn_o_.get(),
                            nullptr, nh, nkv, hd, 1, splits, cur_pos, sc_.attention},
                           st_.get());
        const bool q8_o =
            maybe_quantize_q8(attn_o_.get(), (int64_t)nh * hd, {xq_buf_.get(), xq_meta_.get()}, st_.get());
        mv(L.o, attn_o_.get(), xn_.get(), q8_o);
        launch_scaled_add(x_.get(), xn_.get(), sc_.residual, d, st_.get());
        launch_rmsnorm({x_.get(), L.ffn_norm, xn_.get(), nullptr, d, 1, h_.rms_eps}, st_.get());
        const bool q8_f = maybe_quantize_q8(xn_.get(), d, {xq_buf_.get(), xq_meta_.get()}, st_.get());
        mv(L.gate, xn_.get(), g_.get(), q8_f);
        mv(L.up, xn_.get(), u_.get(), q8_f);
        launch_swiglu(g_.get(), u_.get(), act_.get(), nullptr, ff, st_.get());
        const bool q8_d = maybe_quantize_q8(act_.get(), ff, {xq_buf_.get(), xq_meta_.get()}, st_.get());
        mv(L.down, act_.get(), xn_.get(), q8_d);
        launch_scaled_add(x_.get(), xn_.get(), sc_.residual, d, st_.get());
        if (ds_host && l < ds_host->size() && (*ds_host)[l] != nullptr) {
            HIPCHECK(
                hipMemcpyAsync(xn_.get(), (*ds_host)[l], (size_t)d * sizeof(float), hipMemcpyHostToDevice, st_.get()));
            launch_scaled_add(x_.get(), xn_.get(), 1.0f, d, st_.get());
        }
    }
    if (want_logits) {
        launch_rmsnorm({x_.get(), out_norm_, xn_.get(), nullptr, d, 1, h_.rms_eps}, st_.get());
        const bool q8_lm = maybe_quantize_q8(xn_.get(), d, {xq_buf_.get(), xq_meta_.get()}, st_.get());
        mv(lm_head_, xn_.get(), logits_.get(), q8_lm);
        if (sc_.inv_logits != 1.0f) launch_scale(logits_.get(), sc_.inv_logits, h_.vocab, st_.get());
    }
}

void Forward::prefill_vision_narrow(const std::vector<int32_t>& img_slot, const GraniteDoclingVisionOutput& vision,
                                    int n, int n_logits, float* logits_out) {
    for (int t = 0; t < n; ++t) {
        HIPCHECK(hipMemcpyAsync(x_.get(), host_emb_.data() + (size_t)t * h_.d, (size_t)h_.d * sizeof(float),
                                hipMemcpyHostToDevice, st_.get()));
        std::vector<const float*> ds_ptrs;
        if (img_slot[(size_t)t] >= 0) {
            ds_ptrs.reserve(vision.deepstack.size());
            for (const auto& tap : vision.deepstack) ds_ptrs.push_back(tap.data() + (size_t)img_slot[(size_t)t] * h_.d);
        }
        const bool want_logits = t >= n - n_logits;
        run_narrow_legacy(pos_ + t, want_logits, ds_ptrs.empty() ? nullptr : &ds_ptrs);
        if (want_logits) fetch_logits_pinned(logits_out + (size_t)(t - (n - n_logits)) * h_.vocab);
    }
    pos_ += n;
    if (n_logits == 0) HIPCHECK(hipStreamSynchronize(st_.get()));
}

std::vector<int32_t> Forward::prepare_vision_embeddings(const std::vector<int32_t>& tokens,
                                                        const GraniteDoclingVisionOutput& vision) {
    const int n = (int)tokens.size();
    host_emb_.assign((size_t)n * h_.d, 0.0f);
    std::vector<int32_t> img_slot((size_t)n, -1);
    uint32_t img_cursor = 0;
    for (int s = 0; s < n; ++s) {
        if (tokens[(size_t)s] == h_.image_token_id) {
            if (img_cursor >= vision.n_tokens)
                throw std::runtime_error("HIP granite_docling: more image tokens than vision features");
            const float* feat = &vision.image_features[(size_t)img_cursor * h_.d];
            float* dst = host_emb_.data() + (size_t)s * h_.d;
            for (uint32_t i = 0; i < h_.d; ++i) dst[i] = feat[i] * sc_.embedding;
            img_slot[(size_t)s] = (int32_t)(img_cursor++);
        } else {
            embed_token_into(tokens[(size_t)s], host_emb_.data() + (size_t)s * h_.d);
        }
    }
    if (img_cursor != vision.n_tokens)
        throw std::runtime_error("HIP granite_docling: image token count does not match vision features");
    return img_slot;
}

void Forward::prefill_vision(const std::vector<int32_t>& tokens, const GraniteDoclingVisionOutput& vision, int n_logits,
                             float* logits_out) {
    const int n = (int)tokens.size();
    if (n <= 0) return;
    if (pos_ + n > max_ctx_) throw std::runtime_error("HIP granite_docling: context length exceeded");
    const std::vector<int32_t> img_slot = prepare_vision_embeddings(tokens, vision);
    const bool wide_ok = n >= 16 && (h_.d % 32 == 0) && (h_.d_ff % 32 == 0) && ((h_.n_head * h_.head_dim) % 32 == 0);
    if (!wide_ok) {
        prefill_vision_narrow(img_slot, vision, n, n_logits, logits_out);
        return;
    }
    DeepStackDeviceBuf ds_buf;
    upload_deepstack_buf(img_slot, vision, ds_buf, st_.get());
    for (int off = 0; off < n; off += prefill_chunk_) {
        const int c = std::min(prefill_chunk_, n - off);
        const int rem_after = n - (off + c);
        const int nl = std::max(0, std::min(c, n_logits - rem_after));
        float* out = nl > 0 ? logits_out + (size_t)(n_logits - rem_after - nl) * h_.vocab : nullptr;
        run_wide_embedded(host_emb_.data() + (size_t)off * h_.d, c, nl, out, {&ds_buf.layers, ds_buf.img_slot + off});
    }
    HIPCHECK(hipStreamSynchronize(st_.get()));
}

void Forward::export_kv(uint8_t* dst, int64_t n_pos) const {
    if (n_pos <= 0) return;
    HIPCHECK(hipStreamSynchronize(st_.get()));
    const size_t bytes = (size_t)n_pos * h_.n_head_kv * h_.head_dim * sizeof(_Float16);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        HIPCHECK(hipMemcpy(dst, kc_[l], bytes, hipMemcpyDeviceToHost));
        dst += bytes;
        HIPCHECK(hipMemcpy(dst, vc_[l], bytes, hipMemcpyDeviceToHost));
        dst += bytes;
    }
}

void Forward::import_kv(const uint8_t* src, int64_t n_pos) {
    if (n_pos <= 0) return;
    HIPCHECK(hipStreamSynchronize(st_.get()));
    const size_t bytes = (size_t)n_pos * h_.n_head_kv * h_.head_dim * sizeof(_Float16);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        HIPCHECK(hipMemcpy(kc_[l], src, bytes, hipMemcpyHostToDevice));
        src += bytes;
        HIPCHECK(hipMemcpy(vc_[l], src, bytes, hipMemcpyHostToDevice));
        src += bytes;
    }
}

}  // namespace tona::gpu::granite_docling
