// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/mineru/fast_ops.h"

#include <stdexcept>

#include "cpu/ops/gemm_blocked.h"
#include "cpu/ops/gemm_q8.h"

namespace tona::mineru::fast {

namespace {

constexpr uint32_t kTypeF32 = 0, kTypeF16 = 1, kTypeQ8_0 = 8;  // ggml type ids

}  // namespace

void linear(const float* x, int64_t m, const TensorInfo& w, const TensorInfo* bias, float* out, int threads) {
    if (w.dims.size() < 2) throw std::runtime_error("MinerU: linear weight is not a matrix");
    const int64_t n = static_cast<int64_t>(w.dims.back()), k = static_cast<int64_t>(w.elements()) / n;
    const float* b = bias ? reinterpret_cast<const float*>(bias->data) : nullptr;
    if (w.type == kTypeQ8_0 && k % cpu::ops::kQ8Block == 0) {
        // Scratch for the quantized activations; per thread so concurrent requests never share it
        thread_local cpu::ops::Q8Matrix scratch;
        cpu::ops::LinearQ8Args a;
        a.x = x;
        a.m = m;
        a.w = &w;
        a.bias = b;
        a.out = out;
        a.n_threads = threads;
        a.scratch = &scratch;
        cpu::ops::linear_q8_0(a);
    } else if (w.type == kTypeF16) {
        cpu::ops::GemmF16Args a;
        a.a = x;
        a.w = reinterpret_cast<const uint16_t*>(w.data);
        a.bias = b;
        a.out = out;
        a.m = m;
        a.k = k;
        a.n = n;
        a.n_threads = threads;
        cpu::ops::gemm_f16_blocked(a);
    } else if (w.type == kTypeF32) {
        cpu::ops::GemmF32Args a;
        a.a = x;
        a.w = reinterpret_cast<const float*>(w.data);
        a.bias = b;
        a.out = out;
        a.m = m;
        a.k = k;
        a.n = n;
        a.n_threads = threads;
        cpu::ops::gemm_f32_blocked(a);
    } else {
        throw std::runtime_error("MinerU: unsupported weight type " + std::to_string(w.type));
    }
}

}  // namespace tona::mineru::fast
