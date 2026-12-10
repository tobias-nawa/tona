// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Tiled Q8_0 x Q8_0 CPU GEMM with runtime SIMD dispatch (AVX-512 VNNI, AVX2+FMA, NEON, scalar) via TeamPool.
#pragma once

#include <cstdint>
#include <vector>

#include "gguf/gguf.h"

namespace tona::models::audio::ops {

inline constexpr int kQ8Block = 32;

#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[kQ8Block];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8_0) == 34);

// Row-major quantized activations [rows, k], k % 32 == 0, matching ggml Q8_0 block quantization.
struct Q8Matrix {
    int64_t rows = 0;
    int64_t k = 0;
    std::vector<int8_t> q;
    std::vector<float> d;

    void resize(int64_t r, int64_t width) {
        rows = r;
        k = width;
        q.resize(static_cast<size_t>(r * width));
        d.resize(static_cast<size_t>(r * (width / kQ8Block)));
    }
};

enum class Q8Kernel {
    Auto,
    Scalar,
    Avx2,
    Avx512Vnni,
    Neon,
};

// Quantizes row-major F32 matrix [rows, k] (k % 32 == 0) into Q8Matrix with F16-rounded block scales.
void quantize_f32_to_q8(const float* x, int64_t rows, int64_t k, Q8Matrix& out, int n_threads = 1);

// Computes out[m, n] = sum_k a[m, k] * w[n, k] (+ bias[n]) where w is GGML Q8_0 [K, N].
// If accumulate is true, adds into out (bias is ignored when accumulate is true).
struct GemmQ8Args {
    const Q8Matrix* a = nullptr;
    const TensorInfo* w = nullptr;
    const float* bias = nullptr;
    float* out = nullptr;
    int n_threads = 1;
    bool accumulate = false;
    Q8Kernel kernel = Q8Kernel::Auto;
};

void gemm_q8_0(const GemmQ8Args& args);

struct LinearQ8Args {
    const float* x = nullptr;
    int64_t m = 0;
    const TensorInfo* w = nullptr;
    const float* bias = nullptr;
    float* out = nullptr;
    int n_threads = 1;
    Q8Matrix* scratch = nullptr;
};

// Convenience helpers: quantize F32 input [m, k] and run gemm_q8_0. When scratch is provided, reuses it across calls.
void linear_q8_0(const LinearQ8Args& args);
void linear_q8_0(const float* x, int64_t m, const TensorInfo& w, const float* bias, float* out, int n_threads = 1);

// Runtime feature queries and internal micro-kernel entry point.
bool has_q8_avx512_vnni();
bool has_q8_avx2();

namespace detail {

// Computes one N-tile [n0, n0 + nr) (1 <= nr <= 4) across all rows m in [0, a.rows) using AVX-512 VNNI.
void gemm_q8_tile_avx512(const GemmQ8Args& args, const BlockQ8_0* w_blocks, int64_t n0, int64_t nr);

}  // namespace detail

}  // namespace tona::models::audio::ops
