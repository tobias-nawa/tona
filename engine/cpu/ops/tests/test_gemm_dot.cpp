// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The blocked AVX-512 dot GEMM against the 4-column kernels: every output must be bit-identical, for any m, n and k
// (tails included), with and without bias and accumulate, and for any thread count. A call with one row always takes
// the 4-column kernels, so row-by-row calls are the reference.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cpu/ops/gemm_blocked.h"
#include "cpu/ops/gemm_f16.h"
#include "gguf/quant.h"

namespace {

using namespace tona;
using namespace tona::cpu::ops;

int g_failures = 0;

void check(bool cond, const char* msg, int64_t m, int64_t k, int64_t n) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s (m=%lld k=%lld n=%lld)\n", msg, static_cast<long long>(m),
                     static_cast<long long>(k), static_cast<long long>(n));
        ++g_failures;
    }
}

std::vector<float> noise(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t x = seed * 2654435761u + 1;
    for (float& f : v) {
        x = x * 1664525u + 1013904223u;
        f = (static_cast<float>(x >> 8) / 8388608.0f - 1.0f) * 3.0f;
    }
    return v;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void run_case(int64_t m, int64_t k, int64_t n, bool bias, bool accumulate, bool f16) {
    const auto a = noise(static_cast<size_t>(m * k), 1);
    const auto w32 = noise(static_cast<size_t>(n * k), 2);
    std::vector<uint16_t> w16(w32.size());
    for (size_t i = 0; i < w32.size(); ++i) w16[i] = fp32_to_fp16(w32[i]);
    const auto b = noise(static_cast<size_t>(n), 3);
    const auto init = noise(static_cast<size_t>(m * n), 4);
    auto call = [&](int64_t rows, const float* arows, float* out, int threads) {
        if (f16) {
            GemmF16Args g;
            g.a = arows, g.w = w16.data(), g.bias = bias ? b.data() : nullptr, g.out = out;
            g.m = rows, g.k = k, g.n = n, g.n_threads = threads, g.accumulate = accumulate;
            gemm_f16_blocked(g);
        } else {
            GemmF32Args g;
            g.a = arows, g.w = w32.data(), g.bias = bias ? b.data() : nullptr, g.out = out;
            g.m = rows, g.k = k, g.n = n, g.n_threads = threads, g.accumulate = accumulate;
            gemm_f32_blocked(g);
        }
    };
    std::vector<float> ref = init, one = init, many = init;
    // blocks of 8 rows (below the blocked path's threshold) keep the 4-row grouping of a full call
    for (int64_t r0 = 0; r0 < m; r0 += 8) call(std::min<int64_t>(8, m - r0), a.data() + r0 * k, ref.data() + r0 * n, 1);
    call(m, a.data(), one.data(), 1);
    call(m, a.data(), many.data(), 5);
    check(same_bits(ref, one),
          f16 ? "f16 blocked equals the 4-column kernels" : "f32 blocked equals the 4-column kernels", m, k, n);
    check(same_bits(one, many), "thread count does not change the bits", m, k, n);
}

}  // namespace

int main() {
    const int64_t shapes[][3] = {{12, 64, 8},     {13, 80, 11},   {37, 1280, 70}, {64, 80, 129},  {50, 588, 33},
                                 {100, 5476, 80}, {19, 5120, 40}, {7, 64, 16},    {200, 896, 150}};
    for (const auto& s : shapes) {
        for (int mode = 0; mode < 3; ++mode) {
            for (int f16 = 0; f16 < 2; ++f16) run_case(s[0], s[1], s[2], mode >= 1, mode == 2, f16 != 0);
        }
    }
    if (g_failures == 0) std::printf("gemm_dot: ok\n");
    return g_failures == 0 ? 0 : 1;
}
