// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// SigLIP2 vision encoder, pixel-shuffle connector (coarse/fine routes), fixed 2D sinusoidal position embeddings,
// DeepStack multi-layer mergers, and optional density router for Granite Docling V2.
#pragma once

#include <cstdint>
#include <vector>

#include "models/binder.h"
#include "models/granite_docling/hparams.h"

namespace tona {

struct GraniteDoclingVisionLayer {
    T ln1_w = nullptr, ln1_b = nullptr;
    T attn_q_w = nullptr, attn_q_b = nullptr;
    T attn_k_w = nullptr, attn_k_b = nullptr;
    T attn_v_w = nullptr, attn_v_b = nullptr;
    T attn_out_w = nullptr, attn_out_b = nullptr;
    T ln2_w = nullptr, ln2_b = nullptr;
    T ffn_up_w = nullptr, ffn_up_b = nullptr;
    T ffn_down_w = nullptr, ffn_down_b = nullptr;
};

struct GraniteDoclingDeepStackMergerWeights {
    T ln_w = nullptr, ln_b = nullptr;
    T fc1_w = nullptr, fc1_b = nullptr;
    T fc2_w = nullptr, fc2_b = nullptr;
};

struct GraniteDoclingConnectorPathWeights {
    T proj_w = nullptr;
    std::vector<GraniteDoclingDeepStackMergerWeights> deepstack_mergers;
};

struct GraniteDoclingDensityRouterWeights {
    T att_w = nullptr, att_b = nullptr;
    T norm_w = nullptr, norm_b = nullptr;
    T fc1_w = nullptr, fc1_b = nullptr;
    T fc2_w = nullptr, fc2_b = nullptr;
};

struct GraniteDoclingVisionWeights {
    T patch_embd_w = nullptr, patch_embd_b = nullptr;
    T pos_embd_w = nullptr;
    std::vector<GraniteDoclingVisionLayer> layers;
    T post_ln_w = nullptr, post_ln_b = nullptr;
    T conn_ln_in_w = nullptr, conn_ln_in_b = nullptr;
    T conn_ln_mid_w = nullptr, conn_ln_mid_b = nullptr;
    T conn_mlp_fc2_w = nullptr;
    T conn_ln_out_w = nullptr, conn_ln_out_b = nullptr;
    GraniteDoclingConnectorPathWeights coarse;
    bool has_fine = false;
    GraniteDoclingConnectorPathWeights fine;
    bool has_router = false;
    GraniteDoclingDensityRouterWeights router;
};

struct GraniteDoclingVisionOutput {
    uint32_t n_tokens = 0;
    std::vector<float> image_features;          // [n_tokens * out_d]
    std::vector<std::vector<float>> deepstack;  // [n_taps][n_tokens * out_d]
    bool has_router_logit = false;
    float router_logit = 0.0f;
    bool prefer_fine = false;
};

struct VisionTileInput {
    const float* pixels = nullptr;  // planar CHW [num_channels, height, width]
    uint32_t height = 0;
    uint32_t width = 0;
    bool fine = false;
};

// Bind all SigLIP2, connector, DeepStack merger, and optional density router tensors.
GraniteDoclingVisionWeights bind_vision_weights(Binder& b, const GraniteDoclingVisionHparams& v);

// Total byte size of all bound vision weights.
uint64_t vision_weight_bytes(const GraniteDoclingVisionWeights& w);

// Convert interleaved RGB uint8 pixels [H, W, 3] to planar CHW float normalized with Granite Docling V2 processor
// stats.
std::vector<float> normalize_rgb_tile(const uint8_t* rgb, uint32_t height, uint32_t width);

// Fixed 2D sine-cosine position embedding for an (grid_h x grid_w) tile: [sin_w | cos_w | sin_h | cos_h]
// (float64->f32).
std::vector<float> build_2d_sinusoidal_pos_embed(uint32_t grid_h, uint32_t grid_w, uint32_t embed_dim);

// Bicubic 2D interpolation of a square [src_side * src_side, d] learned position table onto [dst_h * dst_w, d].
std::vector<float> interpolate_pos_2d(const std::vector<float>& table, uint32_t src_side, uint32_t dst_h,
                                      uint32_t dst_w, uint32_t d);

// Spatial pixel shuffle: [grid_h * grid_w, d] -> [(grid_h/s) * (grid_w/s), d * s * s].
std::vector<float> pixel_shuffle(const std::vector<float>& x, uint32_t grid_h, uint32_t grid_w, uint32_t d,
                                 uint32_t scale);

// CPU FP32 reference forward pass for one image tile through SigLIP2 + pixel-shuffle connector + DeepStack mergers.
GraniteDoclingVisionOutput encode_vision_tile(const GraniteDoclingVisionWeights& w,
                                              const GraniteDoclingVisionHparams& v, const VisionTileInput& in);

}  // namespace tona
