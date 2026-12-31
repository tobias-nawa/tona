// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What Ministral 3 holds in the Mac's one memory pool, counted from the shapes: the mapped weights, the device buffers
// of a pass of `chunk` tokens (backends/metal/models/ministral3/pass.mm Pass::Pass, runner.mm Runner::Runner), and per
// context position the cache plus the F16 tiles a wide pass reads. The setup plans its context with these functions
// and the engine checks its start against the same number (backends/metal/pool_check.h).
#pragma once

#include <algorithm>
#include <cstdint>

namespace tona::ministral3 {

struct BufferShape {
    int64_t d, n_head, n_head_kv, head_dim, d_ff, n_rot, n_layer, vocab;
};

// Pass constants of the Metal backend: BMAX tokens of a decode pass (core/backend_types.h), SMAX slots of the logits,
// ATTN_GPARTS attention parts of head_dim + 2 floats (kernels/params.h), 16 slack rows of Q and O for the 8x8 and 16x8
// prefill tiles, and the largest F16 matrix the dequant GEMM keeps (backends/metal/host_math.h kDequantGemmLimitBytes,
// allocated at the first prompt chunk, not at the load)
inline constexpr int64_t kMetalBmax = 8, kMetalSlots = 4, kMetalAttnParts = 64, kMetalTileSlack = 16;
inline constexpr int64_t kMetalDequantBytes = int64_t{80} << 20;
inline constexpr int64_t kFloat = 4, kHalf = 2;

// Buffers that do not grow with the context, for passes of `chunk` tokens; kv8: the int8 cache with its F32 staging
inline int64_t metal_fixed_buffer_bytes(const BufferShape& s, int64_t chunk, bool kv8) {
    const int64_t nq = s.n_head * s.head_dim, nkv = s.n_head_kv * s.head_dim;
    const int64_t cap = std::max(chunk, kMetalBmax);
    // R, xn, y; K, V; gate, up; token ids; the two rotation tables; the query scale; the int8 staging of K and V
    const int64_t per_token = 3 * s.d + 2 * nkv + 2 * s.d_ff + 1 + 2 * s.n_rot + 1 + (kv8 ? 2 * nkv : 0);
    const int64_t floats = per_token * cap + 2 * nq * (cap + kMetalTileSlack) +
                           kMetalBmax * s.n_head * kMetalAttnParts * (s.head_dim + 2) +
                           kMetalBmax * kMetalSlots * s.vocab + (2 * s.n_layer + 1) * s.d;  // + the norm vectors
    return floats * kFloat + kMetalDequantBytes;
}

// Bytes per context position besides the cache rows: a pass wider than BMAX dequantizes one int8 layer into F16 K and
// V tiles of the whole context first
inline int64_t metal_tile_bytes_per_position(const BufferShape& s, int64_t chunk, bool kv8) {
    return kv8 && std::max(chunk, kMetalBmax) > kMetalBmax ? 2 * s.n_head_kv * s.head_dim * kHalf : 0;
}

struct MetalLoad {
    BufferShape shape;
    int64_t weights;   // mapped bytes of the weights file
    int64_t chunk;     // tokens per prompt chunk (backends/metal/host_math.h metal_prefill_chunk)
    int64_t kv_row;    // cache bytes per position of one slot, all layers (kv_format.h kv_bytes_per_position)
    int64_t seqs = 1;  // slots, each with its own cache
    bool kv8 = true;
};

// The bytes a start with a context of ctx positions holds at its peak
inline int64_t metal_needed_bytes(const MetalLoad& l, int64_t ctx) {
    return l.weights + metal_fixed_buffer_bytes(l.shape, l.chunk, l.kv8) +
           ctx * (l.seqs * l.kv_row + metal_tile_bytes_per_position(l.shape, l.chunk, l.kv8));
}

// The largest context of whole grains whose start holds at most pool - reserve; 0 when not even one grain fits
inline int64_t metal_planned_ctx(const MetalLoad& l, int64_t pool, int64_t reserve, int64_t top, int64_t grain) {
    const int64_t slope = l.seqs * l.kv_row + metal_tile_bytes_per_position(l.shape, l.chunk, l.kv8);
    const int64_t left = pool - reserve - metal_needed_bytes(l, 0);
    if (slope <= 0 || left < slope * grain) return 0;
    return std::min(top, left / slope) / grain * grain;
}

// HIP: the work buffers of a prompt pass of `chunk` tokens that the engine's start takes besides the weights
// (backends/hip/models/ministral3/forward.hip alloc_kv_and_scratch): per token the F32 activations of one layer (two
// residual rows, q, k and v, gate and up), the F16 copy of the widest input and, with the FP8 prefill, its one-byte
// copy and a four-byte scale; with FP8 once the dequantized weight of the largest matrix. The setup plans with the same
// functions, so that the context it shows follows the engine's.
// The pass the HIP start plans its work buffers for (the FP8 prefill may take a larger chunk later from what is spare)
inline constexpr int64_t kHipPlanChunk = 512;
inline int64_t hip_fp8_weight_scratch_bytes(const BufferShape& s) {
    const int64_t nq = s.n_head * s.head_dim, nkv = s.n_head_kv * s.head_dim;
    return std::max({s.d * s.d_ff, s.d * nq, s.d * 2 * nkv});
}
inline int64_t hip_scratch_per_token_bytes(const BufferShape& s, bool fp8) {
    const int64_t nq = s.n_head * s.head_dim, nkv = s.n_head_kv * s.head_dim;
    const int64_t max_in = std::max({s.d, nq, s.d_ff});
    return (2 * s.d + nq + 2 * nkv + 2 * s.d_ff) * kFloat + max_in * (kHalf + (fp8 ? 1 : 0)) + (fp8 ? kFloat : 0);
}
inline int64_t hip_scratch_bytes(const BufferShape& s, int64_t chunk, bool fp8) {
    return std::max<int64_t>(1, chunk) * hip_scratch_per_token_bytes(s, fp8) +
           (fp8 ? hip_fp8_weight_scratch_bytes(s) : 0);
}

}  // namespace tona::ministral3
