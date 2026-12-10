// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Fast CPU F16 x F32 and F32 x F32 GEMM kernels parallelized with TeamPool.
#pragma once

#include <cstdint>

namespace tona::models::audio::ops {

struct GemmF16Args {
    const float* a = nullptr;     // [m, k] F32
    const uint16_t* w = nullptr;  // [n, k] F16 (row-major output rows)
    const float* bias = nullptr;  // [n] optional F32
    float* out = nullptr;         // [m, n] F32
    int64_t m = 0;
    int64_t k = 0;
    int64_t n = 0;
    int n_threads = 1;
    bool accumulate = false;
};

struct GemmF32Args {
    const float* a = nullptr;     // [m, k] F32
    const float* w = nullptr;     // [n, k] F32 (row-major output rows)
    const float* bias = nullptr;  // [n] optional F32
    float* out = nullptr;         // [m, n] F32
    int64_t m = 0;
    int64_t k = 0;
    int64_t n = 0;
    int n_threads = 1;
    bool accumulate = false;
};

// Computes out[m, n] = sum_k a[m, k] * fp16_to_fp32(w[n, k]) (+ bias[n]).
void gemm_f16(const GemmF16Args& args);

// Computes out[m, n] = sum_k a[m, k] * w[n, k] (+ bias[n]).
void gemm_f32(const GemmF32Args& args);

}  // namespace tona::models::audio::ops
