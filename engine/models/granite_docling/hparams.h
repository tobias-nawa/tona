// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Hyperparameters for Granite Docling V2 (500M and 2B): dense GQA text decoder with muP scaling
// (embedding_multiplier, residual_multiplier, attention_multiplier, logits_scaling) plus SigLIP2 vision encoder,
// pixel-shuffle connector, DeepStack multi-layer tap indices, and optional density router.
#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "gguf/gguf.h"

namespace tona {

struct GraniteDoclingVisionHparams {
    // Upper bounds on vision geometry (upstream Granite Docling uses image_size = 512, grid_side = 32);
    // kMaxGridSide * kMaxGridSide = 16,777,216 <= UINT32_MAX prevents uint32_t wraparound in num_patches().
    static constexpr uint32_t kMaxImageSize = 65536;
    static constexpr uint32_t kMaxGridSide = 4096;
    static_assert(static_cast<uint64_t>(kMaxGridSide) * kMaxGridSide <= std::numeric_limits<uint32_t>::max());

    uint32_t n_layer = 0;                     // 12 (500M) or 27 (2B)
    uint32_t d = 0;                           // 768 (500M) or 1152 (2B)
    uint32_t d_ff = 0;                        // 3072 (500M) or 4304 (2B)
    uint32_t n_head = 0;                      // 12 (500M) or 16 (2B)
    uint32_t image_size = 512;                // tile edge in pixels (512)
    uint32_t patch_size = 16;                 // ViT patch edge in pixels (16)
    uint32_t num_channels = 3;                // RGB input planes
    uint32_t out_d = 0;                       // projected text hidden size: 1024 (500M) or 2048 (2B)
    uint32_t scale_factor = 4;                // coarse pixel-shuffle factor: 4 (500M) or 2 (2B)
    bool use_fine_route = false;              // true (500M, fine factor = scale_factor / 2), false (2B)
    float layer_norm_eps = 1e-6f;             // SigLIP2 LayerNorm epsilon
    uint32_t density_router_d = 0;            // 128 (500M) or 0 (2B, absent)
    float density_router_thr = 0.4f;          // sigmoid(logit) >= threshold selects fine route
    std::vector<uint32_t> deepstack_indexes;  // tapped vision layers: {3, 7, 10} (500M) or {8, 16, 24} (2B)

    uint32_t head_dim() const { return n_head ? d / n_head : 0; }
    uint32_t grid_side() const { return patch_size ? image_size / patch_size : 0; }
    uint32_t num_patches() const {
        const uint64_t side = grid_side();
        const uint64_t patches = side * side;
        if (patches > std::numeric_limits<uint32_t>::max())
            throw std::overflow_error("GraniteDoclingVisionHparams::num_patches exceeds uint32_t");
        return static_cast<uint32_t>(patches);
    }
    uint32_t route_scale(bool fine) const { return (fine && use_fine_route) ? (scale_factor / 2) : scale_factor; }
    uint32_t tokens_per_tile(bool fine = false) const {
        const uint32_t s = route_scale(fine);
        if (s == 0) return 0;
        const uint64_t out_side = grid_side() / s;
        const uint64_t tokens = out_side * out_side;
        if (tokens > std::numeric_limits<uint32_t>::max())
            throw std::overflow_error("GraniteDoclingVisionHparams::tokens_per_tile exceeds uint32_t");
        return static_cast<uint32_t>(tokens);
    }
};

struct GraniteDoclingHparams {
    uint32_t n_layer = 0;             // 28 (500M) or 24 (2B)
    uint32_t d = 0;                   // 1024 (500M) or 2048 (2B)
    uint32_t d_ff = 0;                // 2048 (500M) or 8192 (2B)
    uint32_t n_head = 0;              // 16
    uint32_t n_head_kv = 0;           // 4
    uint32_t head_dim = 0;            // 64 (500M) or 128 (2B)
    uint32_t n_rot = 0;               // head_dim (NeoX split-half 1D RoPE)
    uint32_t vocab = 0;               // 133800
    uint32_t native_context = 32768;  // 32768 (500M) or 131072 (2B)
    float rms_eps = 1e-5f;            // RMSNorm epsilon
    float rope_base = 1e7f;           // 10,000,000
    // Granite muP multipliers (verified from upstream ibm-granite/granite-docling-v2-{500m,2b} config.json)
    float embedding_multiplier = 12.0f;  // inputs_embeds *= embedding_multiplier
    float residual_multiplier = 0.263f;  // hidden += sublayer_out * residual_multiplier (0.263 500M, 0.22 2B)
    float attention_multiplier = 0.0f;   // QK^T scaling: 0.015625 (1/64, 500M) or 0.0078125 (1/128, 2B)
    float logits_scaling = 4.0f;         // logits = lm_head(h) / logits_scaling (4 500M, 8 2B)
    int32_t image_token_id = 100337;     // <image> placeholder token id
    uint32_t num_mtp_layers = 0;         // 3 in full serving checkpoints
    bool has_vision = false;
    GraniteDoclingVisionHparams vision;
};

// Parse and validate Granite Docling V2 hyperparameters from GGUF metadata (supports 500M, 2B, and tiny test fixtures).
GraniteDoclingHparams read_granite_docling_hparams(const Gguf& g);

// Primary upstream hyperparameter presets (from ibm-granite/granite-docling-v2-500m and -2b config.json).
GraniteDoclingHparams granite_docling_500m_preset();
GraniteDoclingHparams granite_docling_2b_preset();

}  // namespace tona
