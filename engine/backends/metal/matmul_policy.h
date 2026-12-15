// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape policy for Metal MMA mat-vec dispatch (kernels/matvec_mma.metal; no Metal SDK headers).
#pragma once

#include <cstdint>

namespace tona::metal {

// Half MMA kernel (mvm_*) steps K in 32-element chunks (P.k / 32) and tiles 8 output rows per threadgroup.
constexpr uint32_t kMmaKChunk = 32;
constexpr uint32_t kMmaRowTile = 8;
constexpr int kMmaMinTokens = 3;

inline bool metal_use_mma_shape(uint32_t k, uint32_t rows, uint32_t min_rows, uint32_t vocab, int nb) {
    return nb >= kMmaMinTokens && k > 0 && (k % kMmaKChunk) == 0 && rows > 0 && rows >= min_rows && rows < vocab &&
           (rows % kMmaRowTile) == 0;
}

}  // namespace tona::metal
