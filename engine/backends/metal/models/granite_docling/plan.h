// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host unified-memory budget, geometry, RoPE frequency, and Granite muP scaling formulas for the Metal Granite
// Docling V2 backend (supports 500M, 2B, and arbitrary valid GraniteDoclingHparams without hardcoded model constants).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "models/granite_docling/granite_docling.h"
#include "models/granite_docling/hparams.h"

namespace tona::metal::gd {

constexpr int64_t kMinContext = 256;
constexpr uint64_t kChunkHeadroomBytes = 512ull << 20;  // 512 MiB working-set margin for prefill scratch sizing
constexpr uint64_t kOsSlackMinBytes = 1024ull << 20;    // 1 GiB minimum OS headroom inside recommended working set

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

// KV cache bytes per sequence position across all decoder layers (FP16 or FP32).
inline uint64_t gd_kv_row_bytes(const GraniteDoclingHparams& h, bool kv_fp16) {
    return static_cast<uint64_t>(h.n_layer) * 2u * h.n_head_kv * h.head_dim * (kv_fp16 ? 2u : 4u);
}

// Per-token FP32 activation scratch bytes during chunked prefill (R, xn, y, q, k, v, o, g, u, RoPE tables).
inline uint64_t gd_scratch_per_token_bytes(const GraniteDoclingHparams& h) {
    const uint64_t d = h.d;
    const uint64_t qd = static_cast<uint64_t>(h.n_head) * h.head_dim;
    const uint64_t kvd = static_cast<uint64_t>(h.n_head_kv) * h.head_dim;
    const uint64_t ff = h.d_ff;
    return (3u * d + 2u * qd + 2u * kvd + 2u * ff + h.n_rot + 1u) * sizeof(float);
}

inline uint64_t gd_scratch_bytes(const GraniteDoclingHparams& h, int cap) {
    const uint64_t t = static_cast<uint64_t>(std::max(1, cap));
    // Decode partition buffer: BMAX(8) * n_head * ATTN_GPARTS(64) * (head_dim + 2) * sizeof(float)
    const uint64_t part = 8ull * h.n_head * 64u * (static_cast<uint64_t>(h.head_dim) + 2u) * sizeof(float);
    return t * gd_scratch_per_token_bytes(h) + part;
}

// Mapped decoder weight bytes (handles both tied output == tok_embd and untied LM head checkpoints).
inline uint64_t gd_decoder_weight_bytes(const GraniteDoclingModel& m) {
    uint64_t total = m.tok_embd()->bytes + m.output_norm()->bytes;
    if (m.output() != m.tok_embd()) total += m.output()->bytes;
    for (const GraniteDoclingLayer& L : m.layers()) {
        total += L.attn_norm->bytes + L.attn_q->bytes + L.attn_k->bytes + L.attn_v->bytes + L.attn_output->bytes +
                 L.ffn_norm->bytes + L.ffn_gate->bytes + L.ffn_up->bytes + L.ffn_down->bytes;
    }
    return total;
}

// Mapped embedded SigLIP2 vision weight bytes (0 when vision is absent).
inline uint64_t gd_vision_weight_bytes(const GraniteDoclingModel& m) {
    if (!m.has_vision_weights()) return 0;
    return vision_weight_bytes(m.vision_weights());
}

// Peak transient Metal buffer bytes for encoding one SigLIP2 vision tile on device.
inline uint64_t gd_vision_scratch_bytes(const GraniteDoclingVisionHparams& v) {
    if (v.n_layer == 0 || v.d == 0) return 0;
    const uint64_t np = v.num_patches();
    const uint64_t fine_scale = v.route_scale(v.use_fine_route);
    const uint64_t coarse_tok = v.tokens_per_tile(false);
    const uint64_t fine_tok = v.tokens_per_tile(v.use_fine_route);
    const uint64_t max_tok = std::max(coarse_tok, fine_tok);
    const uint64_t max_merged = static_cast<uint64_t>(v.d) * v.scale_factor * v.scale_factor;
    const uint64_t fine_merged = static_cast<uint64_t>(v.d) * fine_scale * fine_scale;
    const uint64_t shuffled = std::max(coarse_tok * max_merged, fine_tok * fine_merged);
    const uint64_t vit = np * (6u * static_cast<uint64_t>(v.d) + v.d_ff);
    const uint64_t conn = shuffled + 3u * max_tok * v.out_d + v.deepstack_indexes.size() * np * v.d;
    return (vit + conn) * sizeof(float);
}

// Continuous OS headroom reserve inside Metal recommendedMaxWorkingSetSize (10% of working set, at least 1 GiB).
inline uint64_t gd_working_set_slack(uint64_t working_set) { return std::max(kOsSlackMinBytes, working_set / 10u); }

// Continuous prefill chunk sizing from unified-memory working set, aligned to 32 and clamped to [256, 2048].
inline int gd_prefill_chunk(uint64_t working_set, uint64_t fixed_weights, const GraniteDoclingHparams& h,
                            bool kv_fp16) {
    const uint64_t slack = gd_working_set_slack(working_set);
    const uint64_t min_kv = static_cast<uint64_t>(kMinContext) * gd_kv_row_bytes(h, kv_fp16);
    const uint64_t base = fixed_weights + min_kv + slack + kChunkHeadroomBytes;
    if (working_set <= base) return 256;
    const uint64_t avail = working_set - base;
    const uint64_t per_tok = std::max<uint64_t>(1u, gd_scratch_per_token_bytes(h));
    // Cap scratch to at most 1/8 of remaining working set so KV cache retains >= 87.5% of free unified memory.
    const uint64_t raw = ((avail / 8u) / per_tok) / 32u * 32u;
    return static_cast<int>(std::clamp<uint64_t>(raw, 256u, 2048u));
}

struct ContextFitRequest {
    uint64_t working_set = 0;
    uint64_t weight_bytes = 0;
    uint64_t vision_extra = 0;
    int cap = 1024;
    int seqs = 1;
    bool kv_fp16 = true;
    int64_t wanted = 0;
};

// Fit maximum KV context per sequence inside Metal working_set after reserving weights, scratch, vision, and OS slack.
// Returns 0 when fewer than kMinContext tokens fit.
inline int64_t gd_fit_context(const GraniteDoclingHparams& h, const ContextFitRequest& req) {
    const uint64_t fixed =
        req.weight_bytes + req.vision_extra + gd_scratch_bytes(h, req.cap) + gd_working_set_slack(req.working_set);
    const uint64_t row = gd_kv_row_bytes(h, req.kv_fp16) * static_cast<uint64_t>(std::max(1, req.seqs));
    if (req.working_set <= fixed || row == 0) return 0;
    const int64_t fit = static_cast<int64_t>((req.working_set - fixed) / row);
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

}  // namespace tona::metal::gd
