// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Register-tiled, cache-blocked F32 dot-product GEMM for large m with the arithmetic of gemm_f16.cpp / gemm_f32:
// eight partial sums per output over k in steps of 8 (one fused multiply-add per step), the fixed horizontal sum, then
// the k % 8 tail, then the bias. Each output is bit-identical to the 4-column kernels of gemm_f16.cpp; only the loop
// order around the sums changes, so the weights are converted once per block and reused by many rows.
#pragma once

#include <cstdint>

namespace tona::cpu::ops::detail {

struct DotArgs {
    const float* a = nullptr;       // [m, k] F32
    const float* w32 = nullptr;     // [n, k] F32, or null when w16 is set
    const uint16_t* w16 = nullptr;  // [n, k] F16, or null when w32 is set
    const float* bias = nullptr;    // [n] optional
    float* out = nullptr;           // [m, n]
    int64_t m = 0, k = 0, n = 0;
    int n_threads = 1;
    bool accumulate = false;
};

// AVX-512F and DQ at run time
bool dot_avx512_available();

// Requires dot_avx512_available()
void gemm_dot_avx512(const DotArgs& args);

// x[i] = expf(x[i]) sixteen lanes at a time, bit-identical to glibc's expf (see exp_f32.h)
void exp_avx512(float* x, int64_t n);

}  // namespace tona::cpu::ops::detail
