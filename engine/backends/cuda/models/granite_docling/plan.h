// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host VRAM budget, geometry, Split-K, RoPE frequency, and muP scaling formulas for the CUDA Granite Docling V2
// backend (supports 500M, 2B, and arbitrary valid GraniteDoclingHparams without hardcoded model constants).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "backends/cuda/split_pick.h"
#include "models/granite_docling/granite_docling.h"
#include "models/granite_docling/hparams.h"

namespace tona::cuda::granite_docling {

constexpr size_t kArenaAlign = 256;
constexpr int64_t kMinContext = 256;
constexpr int kAttnSplitsMax = 64;
constexpr size_t kChunkHeadroomBytes = 256ULL << 20;  // 256 MiB spare VRAM margin when sizing prefill chunk
constexpr uint32_t kGdMaxHeadDim = 128;               // k_gd_attn_decode_s1 / s2 fixed 128-thread block
constexpr uint32_t kGdMaxRopeDim = 256;               // RoPE pair limit

inline bool gd_q8_aligned(int64_t dim) { return dim >= 32 && (dim % 32) == 0; }

// Float weight types (F32=0, F16=1, BF16=30) read FP32 activations; quantized types require Q8_1 (multiple of 32).
inline bool gd_type_needs_q8(uint32_t type) { return type != 0 && type != 1 && type != 30; }

inline void gd_check_matrix_q8_align(uint32_t type, int64_t in_dim) {
    if (gd_type_needs_q8(type) && !gd_q8_aligned(in_dim))
        throw std::runtime_error("CUDA granite_docling: quantized matrix input dim must be a positive multiple of 32");
}

inline void gd_check_shapes(const GraniteDoclingHparams& h) {
    if (h.n_layer == 0 || h.d == 0 || h.d_ff == 0 || h.vocab == 0)
        throw std::runtime_error("CUDA granite_docling: zero model dimension");
    if (h.n_head == 0 || h.n_head_kv == 0 || h.n_head % h.n_head_kv != 0)
        throw std::runtime_error("CUDA granite_docling: invalid attention head counts");
    if (h.head_dim == 0 || h.head_dim > kGdMaxHeadDim)
        throw std::runtime_error("CUDA granite_docling: head_dim exceeds kernel limit 128");
    if (h.n_rot > kGdMaxRopeDim || h.n_rot > h.head_dim || (h.n_rot % 2) != 0)
        throw std::runtime_error("CUDA granite_docling: invalid RoPE n_rot (must be even, <= head_dim, <= 256)");
}

inline void gd_check_weights(const GraniteDoclingModel& m) {
    auto check_t = [](const TensorInfo* t) {
        if (t && !t->dims.empty()) gd_check_matrix_q8_align(t->type, static_cast<int64_t>(t->dims[0]));
    };
    check_t(m.output());
    for (const GraniteDoclingLayer& L : m.layers()) {
        check_t(L.attn_q);
        check_t(L.attn_k);
        check_t(L.attn_v);
        check_t(L.attn_output);
        check_t(L.ffn_gate);
        check_t(L.ffn_up);
        check_t(L.ffn_down);
    }
}

// Granite muP scaling multipliers derived directly from GraniteDoclingHparams.
struct ScalingParams {
    float embedding = 1.0f;
    float residual = 1.0f;
    float attention = 1.0f;
    float inv_logits = 1.0f;
};

inline ScalingParams gd_scaling_params(const GraniteDoclingHparams& h) {
    return {
        h.embedding_multiplier,
        h.residual_multiplier,
        h.attention_multiplier,
        h.logits_scaling > 0.0f ? 1.0f / h.logits_scaling : 1.0f,
    };
}

inline size_t gd_align_up(size_t n) { return (n + kArenaAlign - 1) & ~(kArenaAlign - 1); }

inline size_t gd_tensor_arena_bytes(const TensorInfo& t, bool as_f32_1d) {
    return gd_align_up(as_f32_1d ? static_cast<size_t>(t.dims[0]) * sizeof(float) : t.bytes);
}

// Ada (sm_89) and Blackwell (sm_120+) support native E4M3 FP8 tensor-core GEMMs.
inline bool gd_supports_fp8(int sm_major, int sm_minor) { return sm_major * 10 + sm_minor >= 89; }

// FP16 KV cache bytes per sequence position across all decoder layers.
inline size_t gd_kv_row_bytes(const GraniteDoclingHparams& h) {
    return static_cast<size_t>(h.n_layer) * 2 * h.n_head_kv * h.head_dim * sizeof(uint16_t);
}

// Temporary dequantized weight scratch sized for the widest dense projection matrix (FP16 fallback + optional FP8
// scale).
inline size_t gd_weight_scratch_bytes(const GraniteDoclingHparams& h, bool use_fp8) {
    const size_t qd = static_cast<size_t>(h.n_head) * h.head_dim;
    const size_t max_w = std::max<size_t>({static_cast<size_t>(h.d_ff) * h.d, qd * h.d});
    const size_t max_out = std::max<size_t>({h.d, h.d_ff, qd});
    return max_w * sizeof(uint16_t) + (use_fp8 ? max_out * sizeof(float) : 0);
}

// Per-token activation scratch bytes during wide prefill.
inline size_t gd_scratch_per_token_bytes(const GraniteDoclingHparams& h, bool use_fp8) {
    const size_t d = static_cast<size_t>(h.d);
    const size_t d_ff = static_cast<size_t>(h.d_ff);
    const size_t qd = static_cast<size_t>(h.n_head) * h.head_dim;
    const size_t kvd = static_cast<size_t>(h.n_head_kv) * h.head_dim;
    const size_t max_in = std::max<size_t>({d, d_ff, qd});
    return (2 * d + 2 * qd + 2 * kvd + 3 * d_ff) * sizeof(float) +
           max_in * (sizeof(uint16_t) + (use_fp8 ? sizeof(uint8_t) : 0)) + (use_fp8 ? sizeof(float) : 0);
}

inline size_t gd_scratch_bytes(const GraniteDoclingHparams& h, int chunk, bool use_fp8) {
    const size_t t = static_cast<size_t>(std::max(1, chunk));
    return t * gd_scratch_per_token_bytes(h, use_fp8) + gd_weight_scratch_bytes(h, use_fp8);
}

// Total decoder weight arena bytes (handles both tied output == tok_embd and untied LM head checkpoints).
inline size_t gd_decoder_weight_bytes(const GraniteDoclingModel& m) {
    size_t total = gd_tensor_arena_bytes(*m.output_norm(), true) + gd_tensor_arena_bytes(*m.output(), false);
    for (const GraniteDoclingLayer& L : m.layers()) {
        total += gd_tensor_arena_bytes(*L.attn_norm, true) + gd_tensor_arena_bytes(*L.ffn_norm, true);
        total += gd_tensor_arena_bytes(*L.attn_q, false) + gd_tensor_arena_bytes(*L.attn_k, false);
        total += gd_tensor_arena_bytes(*L.attn_v, false) + gd_tensor_arena_bytes(*L.attn_output, false);
        total += gd_tensor_arena_bytes(*L.ffn_gate, false) + gd_tensor_arena_bytes(*L.ffn_up, false);
        total += gd_tensor_arena_bytes(*L.ffn_down, false);
    }
    return total;
}

// Estimated VRAM bytes for embedded SigLIP2 vision weights (0 when vision is absent).
inline size_t gd_vision_weight_bytes(const GraniteDoclingModel& m) {
    if (!m.has_vision_weights()) return 0;
    return static_cast<size_t>(vision_weight_bytes(m.vision_weights()));
}

// Peak transient GPU scratch bytes for encoding one SigLIP2 vision tile on device.
inline size_t gd_vision_scratch_bytes(const GraniteDoclingVisionHparams& v) {
    if (v.n_layer == 0 || v.d == 0) return 0;
    const size_t np = v.num_patches();
    const size_t fine_scale = v.route_scale(v.use_fine_route);
    const size_t coarse_tok = v.tokens_per_tile(false);
    const size_t fine_tok = v.tokens_per_tile(v.use_fine_route);
    const size_t max_tok = std::max(coarse_tok, fine_tok);
    const size_t max_merged = static_cast<size_t>(v.d) * v.scale_factor * v.scale_factor;
    const size_t fine_merged = static_cast<size_t>(v.d) * fine_scale * fine_scale;
    const size_t shuffled = std::max(coarse_tok * max_merged, fine_tok * fine_merged);
    const size_t vit = np * (6 * static_cast<size_t>(v.d) + v.d_ff);
    const size_t conn = shuffled + 3 * max_tok * v.out_d + v.deepstack_indexes.size() * np * v.d;
    return (vit + conn) * sizeof(float);
}

// Continuous SM- and bandwidth-based Split-K count for decode GQA FlashDecoding via AttnModel.
inline int gd_attn_splits(int sm_count, double bw_gbps, const GraniteDoclingHparams& h) {
    constexpr int kCands[] = {8, 16, 32};
    if (sm_count <= 0 || bw_gbps <= 0.0 || h.n_head == 0 || h.n_head_kv == 0 || h.head_dim == 0) return 16;
    const AttnModel model{sm_count, bw_gbps, static_cast<int>(h.n_head), static_cast<int>(h.n_head_kv),
                          static_cast<int>(h.head_dim)};
    return std::clamp(split_formula(model, kCands, 3), 1, kAttnSplitsMax);
}

// Largest prefill chunk in {2048, 1024, 512, 256} whose scratch fits inside spare VRAM with headroom for KV cache.
// Under a display watchdog (WDDM 2 s TDR), caps auto chunk to <= 1024 (<= 512 on <= 8 GB GPUs).
inline int gd_prefill_chunk(size_t usable_vram, size_t fixed_weights, const GraniteDoclingHparams& h, bool use_fp8,
                            bool has_watchdog = false) {
    const size_t min_kv = static_cast<size_t>(kMinContext) * gd_kv_row_bytes(h);
    const size_t spare = usable_vram > fixed_weights + min_kv ? usable_vram - fixed_weights - min_kv : 0;
    const int wd_cap = has_watchdog ? (usable_vram < (9ULL << 30) ? 512 : 1024) : 2048;
    for (int c : {2048, 1024, 512, 256}) {
        if (c > wd_cap) continue;
        if (spare >= gd_scratch_bytes(h, c, use_fp8) + kChunkHeadroomBytes) return c;
    }
    return 256;
}

struct ContextFitRequest {
    size_t usable_vram = 0;
    size_t weight_bytes = 0;
    size_t vision_extra = 0;
    int chunk = 1024;
    bool use_fp8 = false;
    int64_t wanted = 0;
};

// Fit maximum KV context length inside usable_vram after reserving weights, scratch, and vision working set.
// Returns 0 when fewer than kMinContext tokens fit.
inline int64_t gd_fit_context(const GraniteDoclingHparams& h, const ContextFitRequest& req) {
    const size_t scratch = gd_scratch_bytes(h, req.chunk, req.use_fp8);
    const size_t fixed = req.weight_bytes + req.vision_extra + scratch;
    const size_t row = gd_kv_row_bytes(h);
    if (req.usable_vram <= fixed || row == 0) return 0;
    const int64_t fit = static_cast<int64_t>((req.usable_vram - fixed) / row);
    if (fit < kMinContext) return 0;
    const int64_t cap = std::min<int64_t>(fit, static_cast<int64_t>(h.native_context));
    return req.wanted > 0 ? std::min(req.wanted, cap) : cap;
}

// Exact FP64 NeoX 1D RoPE inverse frequencies (1 / rope_base^(2*i / n_rot)), matching GraniteDoclingOracle.
inline std::vector<double> gd_build_inv_freq(uint32_t n_rot, float rope_base) {
    const uint32_t half = n_rot / 2;
    std::vector<double> inv(half, 1.0);
    for (uint32_t i = 0; i < half; ++i)
        inv[i] =
            1.0 / std::pow(static_cast<double>(rope_base), 2.0 * static_cast<double>(i) / static_cast<double>(n_rot));
    return inv;
}

}  // namespace tona::cuda::granite_docling
