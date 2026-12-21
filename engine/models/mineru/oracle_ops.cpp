// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/mineru/oracle_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "cpu/team_pool.h"
#include "gguf/quant.h"

namespace tona::mineru::ref {

namespace {

constexpr int64_t kRowBlock = 32;  // rows of w expanded at a time: 32 x 5120 floats stay in the cache

float dot(const float* a, const float* b, int64_t k) {
    float acc[8] = {};
    int64_t i = 0;
    for (; i + 8 <= k; i += 8) {
        for (int j = 0; j < 8; ++j) acc[j] += a[i + j] * b[i + j];
    }
    float s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (; i < k; ++i) s += a[i] * b[i];
    return s;
}

}  // namespace

void linear(const float* x, int64_t m, const TensorInfo& w, const TensorInfo* bias, float* out, int threads) {
    if (w.dims.size() < 2) throw std::runtime_error("oracle linear: weight is not a matrix");
    // the 4D patch kernel [14, 14, 3, width] reads as a matrix of rows of 14 * 14 * 3 weights
    const int64_t n = static_cast<int64_t>(w.dims.back()), k = static_cast<int64_t>(w.elements()) / n;
    const float* b = bias ? reinterpret_cast<const float*>(bias->data) : nullptr;
    const int64_t blocks = (n + kRowBlock - 1) / kRowBlock;
    cpu::parallel_for(
        blocks,
        [&](int64_t blk) {
            thread_local std::vector<float> rows;
            const int64_t r0 = blk * kRowBlock, nr = std::min(kRowBlock, n - r0);
            rows.resize(static_cast<size_t>(nr * k));
            dequantize_rows(w.type, w.data, r0, nr, k, rows.data());
            for (int64_t i = 0; i < m; ++i) {
                for (int64_t r = 0; r < nr; ++r) {
                    out[i * n + r0 + r] = dot(x + i * k, rows.data() + r * k, k) + (b ? b[r0 + r] : 0.0f);
                }
            }
        },
        threads);
}

void layer_norm(const float* x, int64_t m, int64_t d, const LayerNormParams& p, float* out) {
    const float* w = reinterpret_cast<const float*>(p.weight->data);
    const float* b = reinterpret_cast<const float*>(p.bias->data);
    const float eps = p.eps;
    cpu::parallel_for(
        m,
        [&](int64_t i) {
            const float* row = x + i * d;
            double mean = 0.0;
            for (int64_t j = 0; j < d; ++j) mean += row[j];
            mean /= static_cast<double>(d);
            double var = 0.0;
            for (int64_t j = 0; j < d; ++j) var += (row[j] - mean) * (row[j] - mean);
            var /= static_cast<double>(d);
            const float inv = static_cast<float>(1.0 / std::sqrt(var + eps));
            for (int64_t j = 0; j < d; ++j) out[i * d + j] = (row[j] - static_cast<float>(mean)) * inv * w[j] + b[j];
        },
        p.threads);
}

void rms_norm(const float* x, int64_t m, int64_t d, const TensorInfo& weight, float eps, float* out) {
    const float* w = reinterpret_cast<const float*>(weight.data);
    for (int64_t i = 0; i < m; ++i) {
        const float* row = x + i * d;
        double ss = 0.0;
        for (int64_t j = 0; j < d; ++j) ss += static_cast<double>(row[j]) * row[j];
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(d) + eps));
        for (int64_t j = 0; j < d; ++j) out[i * d + j] = row[j] * inv * w[j];
    }
}

float quick_gelu(float x) { return x / (1.0f + std::exp(-1.702f * x)); }
float gelu_erf(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f)); }
float silu(float x) { return x / (1.0f + std::exp(-x)); }

std::vector<float> f32_vector(const TensorInfo& t) {
    std::vector<float> v(t.elements());
    std::memcpy(v.data(), t.data, v.size() * sizeof(float));
    return v;
}

void expand_row(const TensorInfo& w, int64_t row, float* dst) {
    dequantize_rows(w.type, w.data, row, 1, static_cast<int64_t>(w.dims[0]), dst);
}

}  // namespace tona::mineru::ref
