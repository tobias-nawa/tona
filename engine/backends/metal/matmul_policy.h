// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape policy for Metal GEMM and MMA mat-vec dispatch (no Metal SDK headers).
#pragma once

#include <cstdint>

namespace tona::metal {

// GEMM and half MMA kernels step K in 32-element tiles (GK = 32, P.k / 32); MMA tiles 8 output rows per threadgroup.
constexpr uint32_t kGemmKChunk = 32;
constexpr uint32_t kMmaKChunk = 32;
constexpr uint32_t kMmaRowTile = 8;
constexpr int kMmaMinTokens = 3;

// Dense and routed-expert GEMM kernels require K to be a positive multiple of 32; valid 8-aligned F32/F16/BF16 shapes
// that are not 32-aligned fall back to mat-vec dispatches.
inline bool metal_use_gemm_shape(bool gemm, uint32_t k) { return gemm && k >= kGemmKChunk && (k % kGemmKChunk) == 0; }

// When an expert pass requested GEMM, moe_group partitioned glist with gemm_split instead of mvg_split. If K forces a
// fallback out of GEMM, dispatch ungrouped over sl.ids rather than reading glist with a mismatched split width.
inline bool metal_use_grouped_experts_mv(bool gemm, bool grouped) { return grouped && !gemm; }

inline bool metal_use_mma_shape(uint32_t k, uint32_t rows, uint32_t min_rows, uint32_t vocab, int nb) {
    return nb >= kMmaMinTokens && k > 0 && (k % kMmaKChunk) == 0 && rows > 0 && rows >= min_rows && rows < vocab &&
           (rows % kMmaRowTile) == 0;
}

}  // namespace tona::metal
