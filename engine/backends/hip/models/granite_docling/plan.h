// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host VRAM budget, geometry, RoPE frequency, and muP scaling formulas for the HIP Granite Docling V2 backend
// (supports 500M, 2B, and arbitrary valid GraniteDoclingHparams without hardcoded model constants).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "backends/hip/kernels/matvec/matvec_types.h"
#include "models/granite_docling/granite_docling.h"
#include "models/granite_docling/hparams.h"

namespace tona::gpu::granite_docling {

constexpr size_t kArenaAlign = 256;
constexpr int64_t kMinContext = 256;
constexpr size_t kChunkHeadroomBytes = 256ULL << 20;  // 256 MiB spare VRAM margin for prefill scratch sizing
constexpr uint32_t kGdMaxHeadDim = 128;               // k_gd_attn_decode_s1 / k_gd_attn_prefill LDS qs[128]
constexpr uint32_t kGdMaxRopeDim = 256;               // k_gd_rope_kv_shared LDS cs[128], sn[128] (half = n_rot / 2)

inline void gd_check_alignment(const GraniteDoclingHparams& h) {
    const int64_t qd = static_cast<int64_t>(h.n_head) * static_cast<int64_t>(h.head_dim);
    if (!quantize_q8_len_supported(h.d) || !quantize_q8_len_supported(h.d_ff) || !quantize_q8_len_supported(qd))
        throw std::runtime_error(
            "HIP granite_docling: d, d_ff, and n_head * head_dim must be positive multiples of 32");
}

inline void gd_check_shapes(const GraniteDoclingHparams& h) {
    if (h.n_layer == 0 || h.d == 0 || h.d_ff == 0 || h.vocab == 0)
        throw std::runtime_error("HIP granite_docling: zero model dimension");
    if (h.n_head == 0 || h.n_head_kv == 0 || h.n_head % h.n_head_kv != 0)
        throw std::runtime_error("HIP granite_docling: invalid attention head counts");
    if (h.head_dim == 0 || h.head_dim > kGdMaxHeadDim)
        throw std::runtime_error("HIP granite_docling: head_dim exceeds kernel limit 128");
    if (h.n_rot > kGdMaxRopeDim || h.n_rot > h.head_dim || (h.n_rot % 2) != 0)
        throw std::runtime_error("HIP granite_docling: invalid RoPE n_rot (must be even, <= head_dim, <= 256)");
    gd_check_alignment(h);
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

inline size_t gd_padded_tensor_bytes(const TensorInfo& t, size_t read_pad) { return gd_align_up(t.bytes + read_pad); }

// Quantization types supported by HIP matvec / matvec_q8 / gemm_q / dequant_fp8 for dense Granite Docling models:
// F32 (0), F16 (1), Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), BF16 (30).
inline std::vector<uint32_t> gd_supported_quant_types() { return {0, 1, 8, 12, 13, 14, 30}; }

// FP16 KV cache bytes per sequence position across all decoder layers.
inline size_t gd_kv_row_bytes(const GraniteDoclingHparams& h) {
    return static_cast<size_t>(h.n_layer) * 2 * h.n_head_kv * h.head_dim * sizeof(uint16_t);
}

// Temporary E4M3 FP8 dequantization weight buffer sized for the widest dense projection matrix.
inline size_t gd_fp8_weight_scratch_bytes(const GraniteDoclingHparams& h) {
    const size_t qd = static_cast<size_t>(h.n_head) * h.head_dim;
    const size_t kvd = static_cast<size_t>(h.n_head_kv) * h.head_dim;
    return std::max<size_t>(
        {static_cast<size_t>(h.d) * h.d_ff, static_cast<size_t>(h.d) * qd, static_cast<size_t>(h.d) * 2 * kvd});
}

// Activation scratch bytes per token during wide prefill (FP32 activations + FP16/FP8 matmul inputs).
inline size_t gd_scratch_per_token_bytes(const GraniteDoclingHparams& h, bool fp8) {
    const size_t qd = static_cast<size_t>(h.n_head) * h.head_dim;
    const size_t kvd = static_cast<size_t>(h.n_head_kv) * h.head_dim;
    const size_t max_in = std::max<size_t>({h.d, qd, h.d_ff});
    return (2 * h.d + qd + 2 * kvd + 2 * h.d_ff) * sizeof(float) + max_in * (sizeof(uint16_t) + (fp8 ? 1 : 0)) +
           (fp8 ? sizeof(float) : 0);
}

inline size_t gd_scratch_bytes(const GraniteDoclingHparams& h, int chunk, bool fp8) {
    const size_t t = static_cast<size_t>(std::max(1, chunk));
    return t * gd_scratch_per_token_bytes(h, fp8) + (fp8 ? gd_fp8_weight_scratch_bytes(h) : 0);
}

// Total decoder weight arena bytes (handles both tied output == tok_embd and untied LM head checkpoints).
inline size_t gd_decoder_weight_bytes(const GraniteDoclingModel& m, size_t read_pad) {
    const size_t norm_b = gd_align_up(static_cast<size_t>(m.hp().d) * sizeof(float) + read_pad);
    size_t n = norm_b + gd_padded_tensor_bytes(*m.output(), read_pad);
    for (const GraniteDoclingLayer& L : m.layers()) {
        n += 2 * norm_b;
        n += gd_padded_tensor_bytes(*L.attn_q, read_pad) + gd_padded_tensor_bytes(*L.attn_k, read_pad) +
             gd_padded_tensor_bytes(*L.attn_v, read_pad) + gd_padded_tensor_bytes(*L.attn_output, read_pad) +
             gd_padded_tensor_bytes(*L.ffn_gate, read_pad) + gd_padded_tensor_bytes(*L.ffn_up, read_pad) +
             gd_padded_tensor_bytes(*L.ffn_down, read_pad);
    }
    return n;
}

// Estimated VRAM bytes for embedded SigLIP2 vision weights (F16/F32 stored weights, 0 when vision is absent).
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
    // x + h + q + k + v + att + ffn_up + shuffled + projected + deepstack taps
    const size_t vit = np * (6 * static_cast<size_t>(v.d) + v.d_ff);
    const size_t conn = shuffled + 3 * max_tok * v.out_d + v.deepstack_indexes.size() * np * v.d;
    return (vit + conn) * sizeof(float);
}

// Continuous multiProcessorCount-scaled Split-K count for decode FlashDecoding (32 on 16-WGP RX 9060 XT).
inline int gd_attn_splits(int mp_count) { return std::clamp((mp_count > 0 ? mp_count : 16) * 2, 16, 128); }

// Largest prefill chunk in {2048, 1024, 512, 256} whose scratch fits inside spare_vram with 256 MiB headroom.
inline int gd_prefill_chunk(int64_t spare_vram, size_t per_tok_bytes, size_t w8_bytes) {
    for (int c : {2048, 1024, 512, 256}) {
        const int64_t need =
            static_cast<int64_t>(static_cast<size_t>(c) * per_tok_bytes + w8_bytes + kChunkHeadroomBytes);
        if (spare_vram >= need) return c;
    }
    return 256;
}

// Fit maximum KV context length inside free_vram after reserving weights, scratch, vision working set, and desktop
// headroom. Returns 0 when fewer than kMinContext tokens fit.
inline int64_t gd_fit_context(const GraniteDoclingHparams& h, int64_t free_vram, int64_t reserve_bytes,
                              size_t weight_bytes, int64_t wanted, size_t vision_extra = 0) {
    const int64_t scratch = static_cast<int64_t>(gd_scratch_bytes(h, 512, true));
    const int64_t fixed = static_cast<int64_t>(weight_bytes + vision_extra) + scratch + reserve_bytes;
    const int64_t avail = free_vram - fixed;
    const int64_t row = static_cast<int64_t>(gd_kv_row_bytes(h));
    if (avail <= 0 || row <= 0) return 0;
    const int64_t fit = avail / row;
    if (fit < kMinContext) return 0;
    const int64_t cap = std::min<int64_t>(fit, static_cast<int64_t>(h.native_context));
    return wanted > 0 ? std::min(wanted, cap) : cap;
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

}  // namespace tona::gpu::granite_docling
