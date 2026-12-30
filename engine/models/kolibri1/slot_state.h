// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What one conversation of Kolibri 1.1 (Bienenelfe) holds in HIP Mega state buffers besides its NVFP4 KV cache, in
// bytes: the f16 sliding-window ring of every window layer (stored in float-sized allocations) and, for each sparse
// layer that owns K/V, the NVFP4 block-summary rows plus the raw k0 ring. The HIP program allocates from these terms
// (backends/hip/models/kolibri1), and the setup sums them (installer/core/setup/hip_slot_state.cpp).
#pragma once

#include <cstdint>

#include "models/kolibri1/kolibri1.h"

namespace tona::kolibri1 {

inline constexpr uint64_t kNvfp4Block = 16;

// Packed NVFP4 bytes per head: 4-bit nibbles (head_dim / 2) plus one E4M3 scale per 16 values (72 bytes for head_dim
// 128, matching backends/hip/models/kolibri1/nvfp4_dev.h kNvfp4HeadBytes).
inline constexpr uint64_t nvfp4_head_bytes(uint32_t head_dim) {
    return static_cast<uint64_t>(head_dim) / 2 + static_cast<uint64_t>(head_dim) / kNvfp4Block;
}

// 4-byte aligned block row stride for per-slot patching of blk_sum buffers.
inline int64_t hip_max_blocks(const Kolibri1Hparams& h, int64_t max_ctx) {
    if (h.pool_block == 0 || max_ctx <= 0) return 0;
    const int64_t pblk = static_cast<int64_t>(h.pool_block);
    const int64_t raw_blk = (max_ctx + pblk - 1) / pblk + 1;
    return ((raw_blk + 3) / 4) * 4;
}

// Float-sized allocation per sliding-window layer: rcap * 2 * n_head_kv * head_dim f16 values.
inline uint64_t hip_ring_floats(const Kolibri1Hparams& h, int bmax) {
    return static_cast<uint64_t>(h.window + bmax) * h.n_head_kv * h.head_dim;
}

// Float-sized allocation for blk_sum per sparse layer that owns K/V.
inline uint64_t hip_blk_floats(const Kolibri1Hparams& h, int64_t max_ctx) {
    const uint64_t max_blk = static_cast<uint64_t>(hip_max_blocks(h, max_ctx));
    return (max_blk * nvfp4_head_bytes(h.head_dim) + 3) / 4;
}

// Float-sized allocation for raw k0 ring per sparse layer that owns K/V.
inline uint64_t hip_raw_floats(const Kolibri1Hparams& h, int bmax) {
    return static_cast<uint64_t>(h.pool_block + bmax) * h.head_dim;
}

// All HIP state buffers of one Kolibri 1.1 conversation in bytes (`max_ctx`: context length; `bmax`: tokens per pass).
inline uint64_t hip_slot_state_bytes(const Kolibri1Hparams& h, int max_ctx, int bmax) {
    uint64_t window_layers = 0, sparse_own_layers = 0;
    for (uint32_t l = 0; l < h.n_layer; l++) {
        if (h.is_window[l])
            window_layers++;
        else if (h.owns_kv(l))
            sparse_own_layers++;
    }
    const uint64_t ring = hip_ring_floats(h, bmax);
    const uint64_t blk = hip_blk_floats(h, max_ctx);
    const uint64_t raw = hip_raw_floats(h, bmax);
    return (window_layers * ring + sparse_own_layers * (blk + raw)) * sizeof(float);
}

}  // namespace tona::kolibri1
