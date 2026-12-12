// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host-side FP8 dequantization dimension limits (no CUDA runtime headers, unit-tested under ctest -L unit).
#pragma once
#include <cstdint>

namespace tona::cuda {

// Default per-block shared memory limit on CUDA devices is 48 KiB (49,152 B). k_dequant_q8_to_fp8 allocates
// k * sizeof(__half) bytes of dynamic shared memory plus 32 B of static shared memory (float smem[8]), so
// max k = floor((49152 - 32) / 2 / 32) * 32 = 24544 (49,088 + 32 = 49,120 B <= 49,152 B).
constexpr int kMaxFp8DequantK = 24544;

constexpr bool fp8_dequant_k_valid(int k) { return k > 0 && (k % 32) == 0 && k <= kMaxFp8DequantK; }

// Ministral 3 FP8 prefill requires sm_89+ (Ada/Blackwell) and every projection input dimension (d, d_ff,
// n_head * head_dim) to satisfy the single-pass FP8 dequant kernel shared-memory bound.
constexpr bool m3_fp8_supported(int sm_major, int sm_minor, int d, int d_ff, int q_dim) {
    if (sm_major * 10 + sm_minor < 89) return false;
    return fp8_dequant_k_valid(d) && fp8_dequant_k_valid(d_ff) && fp8_dequant_k_valid(q_dim);
}

}  // namespace tona::cuda
