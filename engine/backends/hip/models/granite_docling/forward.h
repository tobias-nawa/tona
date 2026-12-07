// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HIP forward engine for Granite Docling V2 (500M and 2B): resident decoder weights, FP16 KV caches, Granite muP
// scaling (embedding/residual/attention/logits), NeoX 1D RoPE, int8 decode + WMMA/FP8 wide prefill, virtual-token
// image rows, and lazy GPU SigLIP2 + DeepStack vision encoding.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "backends/hip/kernels/matvec/matvec.h"
#include "backends/hip/models/granite_docling/plan.h"
#include "core/image_rows.h"
#include "models/granite_docling/granite_docling.h"

namespace tona::gpu::granite_docling {

class VisionForward;

struct WeightView {
    const void* ptr = nullptr;
    uint32_t type = 0;
    int64_t in = 0, out = 0, row_bytes = 0;
};

struct LayerWeights {
    const float* attn_norm = nullptr;
    WeightView q, k, v, o;
    const float* ffn_norm = nullptr;
    WeightView gate, up, down;
};

class Forward {
public:
    Forward(const GraniteDoclingModel& m, int64_t max_ctx);
    ~Forward();
    Forward(const Forward&) = delete;
    Forward& operator=(const Forward&) = delete;

    // Run n tokens starting at pos_, returning logits for the last n_logits tokens (0 <= n_logits <= n).
    void run(const int32_t* tokens, int n, int n_logits, float* logits_out);

    // Encode a single document image tile on GPU using the embedded SigLIP2 + connector + DeepStack encoder.
    GraniteDoclingVisionOutput encode_vision(const VisionTileInput& in);

    // Prefill a token sequence with image_token_id slots replaced by vision.image_features and DeepStack residual
    // taps injected unscaled after the first vision.deepstack.size() decoder layers.
    void prefill_vision(const std::vector<int32_t>& tokens, const GraniteDoclingVisionOutput& vision, int n_logits,
                        float* logits_out);

    bool set_image_rows(const backend::ImageRows* rows);
    void reset() { pos_ = 0; }
    void set_pos(int64_t p) { pos_ = p; }
    int64_t pos() const { return pos_; }
    int64_t max_ctx() const { return max_ctx_; }

    void export_kv(uint8_t* dst, int64_t n_pos) const;
    void import_kv(const uint8_t* src, int64_t n_pos);
    size_t kv_row_bytes() const { return gd_kv_row_bytes(h_); }
    size_t vram_bytes() const;
    int prefill_chunk() const { return prefill_chunk_; }

private:
    struct DeepStackView {
        const std::vector<float*>* layers = nullptr;
        const int32_t* img_slot = nullptr;
    };

    void upload_weights();
    void alloc_kv_and_scratch();
    void embed_token_into(int32_t token, float* dst) const;
    void run_narrow(const int32_t* tokens, int n, int n_logits, float* logits_out);
    void run_narrow_legacy(int64_t cur_pos, bool want_logits, const std::vector<const float*>* ds_host);
    void decode_layer(uint32_t l, int64_t cur_pos, const int64_t* pos_dev, int splits);
    void record_decode_step(int64_t cur_pos, const int64_t* pos_dev, bool with_logits);
    void ensure_decode_graph();
    void stage_decode_input(int32_t token, bool with_pos);
    void fetch_logits_pinned(float* dst) const;
    void run_decode_one(int32_t token, float* logits_out);
    void run_wide_attn(uint32_t l, int n, bool prev_flushed);
    void run_wide_ffn(uint32_t l, int n);
    bool run_wide_layer(uint32_t l, int n, bool prev_flushed, const DeepStackView& ds);
    void run_wide_embedded(const float* host_emb, int n, int n_logits, float* logits_out, const DeepStackView& ds);
    void prefill_vision_narrow(const std::vector<int32_t>& img_slot, const GraniteDoclingVisionOutput& vision, int n,
                               int n_logits, float* logits_out);
    std::vector<int32_t> prepare_vision_embeddings(const std::vector<int32_t>& tokens,
                                                   const GraniteDoclingVisionOutput& vision);
    void mv(const WeightView& w, const float* x, float* y, bool use_xq) const;
    void proj_wide(const WeightView& w, const _Float16* x16, float* y, int nt) const;
    void proj_fp8_prequant(const WeightView& w, float* y, int nt) const;
    void proj_fp8_qkv(const LayerWeights& L, int nt) const;
    void proj_prefill(const WeightView& w, float* y, int nt, bool allow_fp8) const;
    void finish_logits(float* dst) const;

    const GraniteDoclingModel& m_;
    const GraniteDoclingHparams& h_;
    ScalingParams sc_{};
    int64_t max_ctx_ = 0;
    int64_t pos_ = 0;
    size_t vram_bytes_ = 0;
    hipStream_t st_ = nullptr;
    int prefill_chunk_ = 1024;
    int attn_splits_ = 32;
    bool fp8_on_ = false;
    bool fp8_out_ = false;
    bool graph_on_ = false;
    bool decode_warm_ = false;
    size_t w8_bytes_ = 0;
    const backend::ImageRows* image_rows_ = nullptr;

    uint8_t* w_arena_ = nullptr;
    const float* out_norm_ = nullptr;
    WeightView lm_head_{};
    std::vector<LayerWeights> layers_;
    double* inv_freq_dev_ = nullptr;

    // FP16 KV caches: [n_layer][max_ctx * n_kv * hd] each for K and V
    _Float16* kv_buf_ = nullptr;
    std::vector<_Float16*> kc_, vc_;

    // Scratch buffers (sized for prefill_chunk_)
    float *x_ = nullptr, *xn_ = nullptr, *q_ = nullptr, *k_ = nullptr, *v_ = nullptr;
    float *attn_o_ = nullptr, *g_ = nullptr, *u_ = nullptr, *act_ = nullptr, *logits_ = nullptr;
    float *part_o_ = nullptr, *part_m_ = nullptr, *part_s_ = nullptr;
    _Float16* x16_ = nullptr;
    uint8_t *x8_ = nullptr, *w8_ = nullptr;
    float *sx_ = nullptr, *sw_ = nullptr;
    int8_t* xq_buf_ = nullptr;
    Q8Meta* xq_meta_ = nullptr;
    int64_t* pos_dev_ = nullptr;
    float* host_emb_pin_ = nullptr;
    int64_t* host_pos_pin_ = nullptr;
    float* host_logits_pin_ = nullptr;
    hipGraphExec_t decode_graph_ = nullptr;
    std::vector<float> host_emb_;
    std::unique_ptr<VisionForward> vision_;
};

}  // namespace tona::gpu::granite_docling
