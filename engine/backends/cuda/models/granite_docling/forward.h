// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA forward engine for Granite Docling V2 (500M and 2B): single-arena VRAM weights, per-layer FP16 KV cache,
// Granite muP scaling (embedding/residual/attention/logits), NeoX 1D RoPE, CUDA-Graph-captured single-token decode,
// width-invariant batched decode, Tensor-Core / Warp32 FlashAttention prefill, virtual-token image rows, and lazy
// GPU SigLIP2 + DeepStack vision encoding.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/models/granite_docling/plan.h"
#include "core/image_rows.h"
#include "models/granite_docling/granite_docling.h"

namespace tona::cuda::granite_docling {

class VisionForward;

struct WeightView {
    const uint8_t* ptr = nullptr;
    uint32_t type = 0;
    int in = 0;
    int out = 0;
    int64_t row_bytes = 0;
};

struct LayerWeights {
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    WeightView q, k, v, o, gate, up, down;
};

class Forward {
public:
    Forward(const GraniteDoclingModel& m, int64_t max_ctx, int prefill_chunk = 1024, bool use_fp8 = false,
            int attn_splits = 16, int wddm_flush_stride = 0);
    ~Forward();
    Forward(const Forward&) = delete;
    Forward& operator=(const Forward&) = delete;

    void reset() { pos_ = 0; }
    void set_pos(int64_t p) { pos_ = p; }
    bool set_image_rows(const backend::ImageRows* rows);
    int64_t pos() const { return pos_; }
    int64_t max_ctx() const { return max_ctx_; }
    int prefill_chunk() const { return prefill_chunk_; }
    size_t vram_bytes() const;
    size_t kv_row_bytes() const { return gd_kv_row_bytes(h_); }

    void run(const int32_t* tokens, int n, int n_logits, float* logits_out);
    GraniteDoclingVisionOutput encode_vision(const VisionTileInput& in);
    void prefill_vision(const std::vector<int32_t>& tokens, const GraniteDoclingVisionOutput& vision, int n_logits,
                        float* logits_out);
    void export_kv(uint8_t* dst, int64_t n_pos) const;
    void import_kv(const uint8_t* src, int64_t n_pos);

private:
    struct DeepStackView {
        const std::vector<float*>* layers = nullptr;
        const int32_t* img_slot = nullptr;
    };

    void alloc_and_upload_weights();
    void alloc_buffers();
    void embed_token_into(int32_t token, float* dst) const;
    void emit_norm_q8(const float* src, const float* w, int nb);
    void emit_decode_layer(uint32_t l, int nb, const int64_t* pos_dev, int64_t pos0, const float* ds_host);
    void emit_decode_step(int nb, const int64_t* pos_dev, int64_t pos0, int n_logits);
    void ensure_decode_graph();
    void run_decode_one(int32_t tok, int n_logits, float* logits_out);
    void run_narrow_batch(const int32_t* tokens, int n, int n_logits, float* logits_out);
    void run_wide_attn(uint32_t l, int n);
    void run_wide_ffn(uint32_t l, int n);
    void run_wide_embedded(const float* host_emb, int n, int n_logits, float* logits_out, const DeepStackView& ds);
    std::vector<int32_t> prepare_vision_embeddings(const std::vector<int32_t>& tokens,
                                                   const GraniteDoclingVisionOutput& vision,
                                                   std::vector<float>& host_emb) const;
    void prefill_vision_narrow(const std::vector<float>& host_emb, const std::vector<int32_t>& img_slot,
                               const GraniteDoclingVisionOutput& vision, int n_logits, float* logits_out);
    void mv(const WeightView& w, const float* xf, float* y, int nb);
    void gemm_wide(const WeightView& w, const __half* x16, float* y, int nt);
    void gemm_wide_fp8(const WeightView& w, const uint8_t* x8, const float* sx, float* y, int nt);
    void proj_wide(const WeightView& w, float* y, int nt);

    const GraniteDoclingModel& m_;
    const GraniteDoclingHparams& h_;
    ScalingParams sc_{};
    int64_t max_ctx_ = 0;
    int prefill_chunk_ = 1024;
    bool use_fp8_ = false;
    int attn_splits_ = 16;
    int wddm_flush_stride_ = 0;
    int64_t pos_ = 0;
    size_t vram_bytes_ = 0;
    bool wide_ok_ = false;
    const backend::ImageRows* image_rows_ = nullptr;
    cudaStream_t st_ = nullptr;
    cudaGraphExec_t dec_graph_ = nullptr;

    DevBuf weight_arena_;
    DevBuf kv_arena_;
    DevBuf inv_freq_dev_;
    DevBuf pos_dev_;
    DevBuf x_, xn_, q_, k_, v_, attn_o_, g_, u_, act_, logits_;
    DevBuf x16_, xq_, xq_meta_;
    DevBuf w_scratch_, w_scale_, x8_, x_scale_;
    DevBuf part_o_, part_m_, part_s_;
    PinnedBuf host_emb_, host_pos_, host_logits_;

    std::vector<LayerWeights> layers_;
    std::vector<__half*> kc_, vc_;
    const float* out_norm_ = nullptr;
    WeightView lm_head_;
    std::unique_ptr<VisionForward> vision_;
};

}  // namespace tona::cuda::granite_docling
