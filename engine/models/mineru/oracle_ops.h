// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Plain FP32 operations of the oracle: loops written for being obviously right, not fast. Weights of any stored type
// are expanded to FP32 row by row. The fast path (milestone 3) is checked against what these produce.
#pragma once

#include <cstdint>
#include <vector>

#include "gguf/gguf.h"

namespace tona::mineru::ref {

// out[i, r] = dot(x[i, :], w[r, :]) + bias[r] for a ggml matrix w with dims {k, n} (or {.., .., k0, n}); x is [m, k],
// out is [m, n]. bias may be null. Rows of w are expanded in blocks, one block per task.
void linear(const float* x, int64_t m, const TensorInfo& w, const TensorInfo* bias, float* out, int threads);

using LinearFn = void (*)(const float* x, int64_t m, const TensorInfo& w, const TensorInfo* bias, float* out,
                          int threads);

struct AttnShape {
    int64_t n;  // tokens
    int heads;
    int head_dim;
    int threads;
};

// Full (unmasked) attention over q, k, v of [n, heads * head_dim]; out has the same layout
using AttentionFn = void (*)(const float* q, const float* k, const float* v, const AttnShape& shape, float* out);

// The arithmetic the model code runs on: the plain loops of this file for the oracle, SIMD kernels for the fast path.
struct Kernels {
    LinearFn linear = ref::linear;
    AttentionFn attention = nullptr;  // vision attention; null: the plain loops
};

struct LayerNormParams {
    const TensorInfo* weight;
    const TensorInfo* bias;
    float eps;
    int threads = 1;  // rows are independent: any count gives the same bits
};

// out[i, :] = (x[i, :] - mean) / sqrt(var + eps) * weight + bias
void layer_norm(const float* x, int64_t m, int64_t d, const LayerNormParams& p, float* out);

// out[i, :] = x[i, :] / sqrt(mean(x^2) + eps) * weight
void rms_norm(const float* x, int64_t m, int64_t d, const TensorInfo& weight, float eps, float* out);

float quick_gelu(float x);  // x * sigmoid(1.702 x)
float gelu_erf(float x);    // x * Phi(x), the exact form of torch.nn.GELU
float silu(float x);

// F32 vector tensor as floats
std::vector<float> f32_vector(const TensorInfo& t);

// One row of a matrix (a token embedding) expanded to FP32
void expand_row(const TensorInfo& w, int64_t row, float* dst);

}  // namespace tona::mineru::ref
