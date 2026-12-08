// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Vision-integrated prefill (DeepStack residual injection) and KV stash/unstash for CUDA Granite Docling V2.
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "backends/cuda/models/granite_docling/forward.h"
#include "backends/cuda/models/granite_docling/kernels.h"
#include "backends/cuda/models/granite_docling/vision_cuda.h"

namespace tona::cuda::granite_docling {

namespace {

struct DeepStackDeviceBuf {
    std::vector<DevBuf> bufs;
    std::vector<float*> ptrs;
    DevBuf img_slot;
};

void upload_deepstack_buf(const std::vector<int32_t>& img_slot, const GraniteDoclingVisionOutput& vision,
                          DeepStackDeviceBuf& ds_buf, cudaStream_t st) {
    ds_buf.img_slot.alloc(img_slot.size() * sizeof(int32_t));
    cuda_check(cudaMemcpyAsync(ds_buf.img_slot.raw(), img_slot.data(), img_slot.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, st),
               "copy ds slots");
    ds_buf.bufs.resize(vision.deepstack.size());
    ds_buf.ptrs.resize(vision.deepstack.size(), nullptr);
    for (size_t l = 0; l < vision.deepstack.size(); ++l) {
        const size_t bytes = vision.deepstack[l].size() * sizeof(float);
        ds_buf.bufs[l].alloc(std::max<size_t>(bytes, 16));
        cuda_check(cudaMemcpyAsync(ds_buf.bufs[l].raw(), vision.deepstack[l].data(), bytes, cudaMemcpyHostToDevice, st),
                   "copy ds layer");
        ds_buf.ptrs[l] = ds_buf.bufs[l].as<float>();
    }
}

}  // namespace

GraniteDoclingVisionOutput Forward::encode_vision(const VisionTileInput& in) {
    if (!m_.has_vision_weights()) throw std::runtime_error("CUDA granite_docling: model has no vision weights");
    if (!vision_) {
        vision_ = std::make_unique<VisionForward>(m_.vision_weights(), h_.vision, st_);
        for (const TensorInfo& t : m_.gguf().tensors()) {
            if (t.name.starts_with("v.")) m_.gguf().drop(t);
        }
    }
    return vision_->encode(in);
}

std::vector<int32_t> Forward::prepare_vision_embeddings(const std::vector<int32_t>& tokens,
                                                        const GraniteDoclingVisionOutput& vision,
                                                        std::vector<float>& host_emb) const {
    const int n = static_cast<int>(tokens.size());
    host_emb.assign(static_cast<size_t>(n) * h_.d, 0.0f);
    std::vector<int32_t> img_slot(static_cast<size_t>(n), -1);
    uint32_t img_cursor = 0;
    for (int s = 0; s < n; ++s) {
        if (tokens[static_cast<size_t>(s)] == h_.image_token_id) {
            if (img_cursor >= vision.n_tokens)
                throw std::runtime_error("CUDA granite_docling: more image tokens than vision features");
            const float* feat = &vision.image_features[static_cast<size_t>(img_cursor) * h_.d];
            float* dst = host_emb.data() + static_cast<size_t>(s) * h_.d;
            for (uint32_t i = 0; i < h_.d; ++i) dst[i] = feat[i] * sc_.embedding;
            img_slot[static_cast<size_t>(s)] = static_cast<int32_t>(img_cursor++);
        } else {
            embed_token_into(tokens[static_cast<size_t>(s)], host_emb.data() + static_cast<size_t>(s) * h_.d);
        }
    }
    if (img_cursor != vision.n_tokens)
        throw std::runtime_error("CUDA granite_docling: image token count does not match vision features");
    return img_slot;
}

void Forward::prefill_vision_narrow(const std::vector<float>& host_emb, const std::vector<int32_t>& img_slot,
                                    const GraniteDoclingVisionOutput& vision, int n_logits, float* logits_out) {
    const int n = static_cast<int>(img_slot.size());
    const int d = static_cast<int>(h_.d);
    for (int t = 0; t < n; ++t) {
        cuda_check(cudaMemcpyAsync(x_.raw(), host_emb.data() + static_cast<size_t>(t) * d,
                                   static_cast<size_t>(d) * sizeof(float), cudaMemcpyHostToDevice, st_),
                   "copy vision tok");
        const int32_t slot = img_slot[static_cast<size_t>(t)];
        for (uint32_t l = 0; l < h_.n_layer; ++l) {
            const float* ds_ptr = (slot >= 0 && l < vision.deepstack.size())
                                      ? (vision.deepstack[l].data() + static_cast<size_t>(slot) * d)
                                      : nullptr;
            emit_decode_layer(l, 1, nullptr, pos_ + t, ds_ptr);
        }
        if (t >= n - n_logits) {
            if (q8_ok_)
                kern::launch_rmsnorm_q8({x_.as<float>(), out_norm_, xn_.as<float>(), xq_.as<int8_t>(),
                                         xq_meta_.as<kern::Q8Meta>(), d, h_.rms_eps},
                                        1, st_);
            else
                launch_rmsnorm({x_.as<float>(), out_norm_, nullptr, xn_.as<float>(), d, 1, h_.rms_eps}, st_);
            mv(lm_head_, xn_.as<float>(), logits_.as<float>(), 1);
            if (sc_.inv_logits != 1.0f) launch_scale(logits_.as<float>(), sc_.inv_logits, h_.vocab, st_);
            const size_t lb = static_cast<size_t>(h_.vocab) * sizeof(float);
            cuda_check(cudaMemcpyAsync(host_logits_.as<float>(), logits_.raw(), lb, cudaMemcpyDeviceToHost, st_),
                       "copy vision logits");
            cuda_check(cudaStreamSynchronize(st_), "vision narrow sync");
            std::memcpy(logits_out + static_cast<size_t>(t - (n - n_logits)) * h_.vocab, host_logits_.as<float>(), lb);
        }
    }
    pos_ += n;
    if (n_logits == 0) cuda_check(cudaStreamSynchronize(st_), "vision narrow tail sync");
}

void Forward::prefill_vision(const std::vector<int32_t>& tokens, const GraniteDoclingVisionOutput& vision, int n_logits,
                             float* logits_out) {
    const int n = static_cast<int>(tokens.size());
    if (n <= 0) return;
    if (pos_ + n > max_ctx_) throw std::runtime_error("CUDA granite_docling: context length exceeded");
    std::vector<float> host_emb;
    const std::vector<int32_t> img_slot = prepare_vision_embeddings(tokens, vision, host_emb);
    if (!wide_ok_ || n < 16) {
        prefill_vision_narrow(host_emb, img_slot, vision, n_logits, logits_out);
        return;
    }
    DeepStackDeviceBuf ds_buf;
    upload_deepstack_buf(img_slot, vision, ds_buf, st_);
    for (int off = 0; off < n; off += prefill_chunk_) {
        const int c = std::min(prefill_chunk_, n - off);
        const int rem_after = n - (off + c);
        const int nl = std::max(0, std::min(c, n_logits - rem_after));
        float* out = nl > 0 ? logits_out + static_cast<size_t>(n_logits - rem_after - nl) * h_.vocab : nullptr;
        run_wide_embedded(host_emb.data() + static_cast<size_t>(off) * h_.d, c, nl, out,
                          {&ds_buf.ptrs, ds_buf.img_slot.as<int32_t>() + off});
    }
}

void Forward::export_kv(uint8_t* dst, int64_t n_pos) const {
    if (n_pos <= 0) return;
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
    if (n_pos <= 0) return;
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

}  // namespace tona::cuda::granite_docling
