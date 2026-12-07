// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Native CUDA GPU vision encoder for Granite Docling V2: SigLIP2 ViT, pixel-shuffle connector (coarse/fine routes),
// fixed 2D sinusoidal position embeddings, DeepStack multi-layer mergers, and optional density router.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/cuda/device.h"
#include "models/granite_docling/hparams.h"
#include "models/granite_docling/vision.h"

namespace tona::cuda::granite_docling {

struct VitWeight {
    const void* ptr = nullptr;  // float* when is_f32, __half* otherwise
    bool is_f32 = true;
    int in = 0;
    int out = 0;
};

struct VitLayerWeights {
    const float* ln1_w = nullptr;
    const float* ln1_b = nullptr;
    VitWeight q_w, k_w, v_w, o_w;
    const float* q_b = nullptr;
    const float* k_b = nullptr;
    const float* v_b = nullptr;
    const float* o_b = nullptr;
    const float* ln2_w = nullptr;
    const float* ln2_b = nullptr;
    VitWeight up_w, down_w;
    const float* up_b = nullptr;
    const float* down_b = nullptr;
};

struct VitDeepStackWeights {
    const float* ln_w = nullptr;
    const float* ln_b = nullptr;
    VitWeight fc1_w, fc2_w;
    const float* fc1_b = nullptr;
    const float* fc2_b = nullptr;
};

struct VitConnectorPathWeights {
    VitWeight proj_w;
    std::vector<VitDeepStackWeights> deepstack;
};

struct VitRouterWeights {
    VitWeight att_w, fc1_w, fc2_w;
    const float* att_b = nullptr;
    const float* norm_w = nullptr;
    const float* norm_b = nullptr;
    const float* fc1_b = nullptr;
    const float* fc2_b = nullptr;
};

class VisionForward {
public:
    VisionForward(const GraniteDoclingVisionWeights& w, GraniteDoclingVisionHparams v, cudaStream_t st);
    ~VisionForward() = default;
    VisionForward(const VisionForward&) = delete;
    VisionForward& operator=(const VisionForward&) = delete;

    GraniteDoclingVisionOutput encode(const VisionTileInput& in);
    size_t vram_bytes() const { return vram_bytes_; }

private:
    struct Scratch {
        uint32_t n_patches = 0;
        uint32_t max_tok = 0;
        uint32_t max_merged = 0;
        DevBuf x, h, q, k, v, att, ffn, shuf, proj, feat, pos_tmp, patch_in, router_buf;
        std::vector<DevBuf> ds_taps;
    };

    void upload_weights(const GraniteDoclingVisionWeights& w);
    void ensure_scratch(uint32_t n_patches, uint32_t n_tokens, uint32_t merged_d);
    void run_patch_embed(const VisionTileInput& in, uint32_t gh, uint32_t gw);
    void run_layer(const VitLayerWeights& L, uint32_t n_patches);
    float run_router(uint32_t n_patches);
    void run_connector(uint32_t gh, uint32_t gw, uint32_t scale, bool fine, GraniteDoclingVisionOutput& out);

    GraniteDoclingVisionHparams v_;
    cudaStream_t st_ = nullptr;
    size_t vram_bytes_ = 0;
    DevBuf w_arena_;

    VitWeight patch_w_;
    const float* patch_b_ = nullptr;
    const float* pos_embd_ = nullptr;
    std::vector<float> pos_embd_host_;
    std::vector<VitLayerWeights> layers_;
    const float* post_ln_w_ = nullptr;
    const float* post_ln_b_ = nullptr;
    const float* conn_ln_in_w_ = nullptr;
    const float* conn_ln_in_b_ = nullptr;
    const float* conn_ln_mid_w_ = nullptr;
    const float* conn_ln_mid_b_ = nullptr;
    VitWeight conn_mlp_fc2_w_;
    const float* conn_ln_out_w_ = nullptr;
    const float* conn_ln_out_b_ = nullptr;
    VitConnectorPathWeights coarse_;
    bool has_fine_ = false;
    VitConnectorPathWeights fine_;
    bool has_router_ = false;
    VitRouterWeights router_;
    Scratch sc_{};
};

}  // namespace tona::cuda::granite_docling
