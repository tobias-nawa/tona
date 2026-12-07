// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Q8_0 arithmetic of the embedder as plain CPU code: the oracle of the CUDA kernels and the arithmetic of ggml
// (quantize_row_q8_0, ggml_vec_dot_q8_0_q8_0), so the vectors stay close to llama.cpp's. Activations are quantized to
// blocks of 32 (scale = amax / 127, rounded to F16) before every matrix product; the product sums the integer dot
// of each block times the product of the two scales, in the order of the blocks, with one fused multiply-add per block.
#pragma once

#include <cstdint>
#include <vector>

#include "gguf/gguf.h"

namespace tona::qwen3_embed {

constexpr int kBlock = 32;

// One Q8_0 block as stored in the GGUF
struct BlockQ8 {
    uint16_t d;  // F16 scale
    int8_t qs[kBlock];
};
static_assert(sizeof(BlockQ8) == 34);

// Rows of activations or weights in the layout the GPU uses: int8 values [rows][k] and one F32 scale per block
// (an F16 value widened) [rows][k / 32]
struct Q8Rows {
    int64_t rows = 0, k = 0;
    std::vector<int8_t> q;
    std::vector<float> d;
    void resize(int64_t r, int64_t kk) {
        rows = r, k = kk;
        q.assign((size_t)(r * kk), 0);
        d.assign((size_t)(r * kk / kBlock), 0.0f);
    }
};

// ggml's quantize_row_q8_0 on every row of x [rows][k]
void quantize_rows(const float* x, int64_t rows, int64_t k, Q8Rows& out);

// Rows row0 .. row0 + n of a Q8_0 matrix [out][k] of the GGUF, repacked into Q8Rows
void unpack_q8_0(const TensorInfo& w, int64_t row0, int64_t n, Q8Rows& out);

// sum over blocks: fma(float(int dot of the block), scale_a * scale_w, sum), blocks in ascending order
float dot_blocks(const int8_t* qa, const float* da, const int8_t* qw, const float* dw, int64_t n_blocks);

// out[m][n] (+)= a[m] . w[n] for a Q8 activation matrix and a Q8_0 weight tensor in GGUF layout [n][k]; accumulate adds
// to out (the residual) instead of overwriting. Threads over the weight rows.
void matmul_q8(const Q8Rows& a, const TensorInfo& w, float* out, bool accumulate);

// The same product with the activations left in F32 (dot in double): no Q8_0 rounding of the activations. A diagnostic,
// the distance of every Q8_0 implementation from the exact result; not on any serving path.
void matmul_f32_act(const float* a, int64_t m, int64_t k, const TensorInfo& w, float* out, bool accumulate);

}  // namespace tona::qwen3_embed
