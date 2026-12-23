// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The blocked AVX-512 dot GEMM, for any m, n and k (tails included), with and without bias and accumulate:
// - against a double-precision reference within the bound of a dot product of k terms in float,
//   |error| <= 2 k 2^-24 (sum |a w| + |bias| + |initial value|), which holds in every build flavor;
// - thread counts give the same bits (the blocking does not depend on them);
// - when k is a multiple of 8, the bits equal the legacy 4-column kernels: both use only intrinsics and a fixed
//   summation order. A k tail is rounded by compiled scalar code in the legacy kernels, and whether the compiler fuses
//   that multiply and add depends on the build (coverage and Release differ), so tails are not compared bitwise.
// A call with one row always takes the 4-column kernels, so row-by-row calls are the legacy reference.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cpu/ops/gemm_blocked.h"
#include "cpu/ops/gemm_f16.h"
#include "cpu/ops/gemm_f16_kernels.h"
#include "gguf/quant.h"

namespace {

using namespace tona;
using namespace tona::cpu::ops;

int g_failures = 0;
// False while the scalar tiles are forced: they sum in one sequence, so they equal the 8-lane kernels only within the
// bound
bool g_same_as_lanes = true;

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

struct Operands {
    const std::vector<float>& a;
    const std::vector<float>& w;
    const std::vector<float>& bias;
    const std::vector<float>& init;
    int64_t m, k, n;
    bool use_bias, accumulate;
};

// Exact (double) value of one output and the sum of the magnitudes of its terms
void exact_output(const Operands& o, int64_t r, int64_t c, double& sum, double& mag) {
    sum = 0.0;
    mag = 0.0;
    for (int64_t i = 0; i < o.k; ++i) {
        const double p = static_cast<double>(o.a[r * o.k + i]) * static_cast<double>(o.w[c * o.k + i]);
        sum += p;
        mag += std::fabs(p);
    }
    // accumulate adds the product sum to the output and leaves the bias out, as the 4-column kernels
    if (o.use_bias && !o.accumulate) {
        sum += o.bias[c];
        mag += std::fabs(o.bias[c]);
    }
    if (o.accumulate) {
        sum += o.init[r * o.n + c];
        mag += std::fabs(o.init[r * o.n + c]);
    }
}

// Largest error over all outputs relative to its bound; at most 1 passes
double worst_ratio(const std::vector<float>& got, const Operands& o) {
    double worst = 0.0;
    const double unit = 2.0 * static_cast<double>(o.k) * std::ldexp(1.0, -24);
    for (int64_t r = 0; r < o.m; ++r) {
        for (int64_t c = 0; c < o.n; ++c) {
            double sum = 0.0, mag = 0.0;
            exact_output(o, r, c, sum, mag);
            const double err = std::fabs(static_cast<double>(got[r * o.n + c]) - sum);
            worst = std::max(worst, err / (unit * mag + 1e-30));
        }
    }
    return worst;
}

void run_case(int64_t m, int64_t k, int64_t n, bool bias, bool accumulate, bool f16) {
    const auto a = noise(static_cast<size_t>(m * k), 1);
    auto w32 = noise(static_cast<size_t>(n * k), 2);
    std::vector<uint16_t> w16(w32.size());
    for (size_t i = 0; i < w32.size(); ++i) {
        w16[i] = fp32_to_fp16(w32[i]);
        if (f16) w32[i] = fp16_to_fp32(w16[i]);  // the values the F16 kernels see
    }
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
    const double ratio = worst_ratio(one, Operands{a, w32, b, init, m, k, n, bias, accumulate});
    check(ratio <= 1.0,
          f16 ? "f16 blocked is within the float bound of the exact result"
              : "f32 blocked is within the float bound of the exact result",
          m, k, n);
    check(same_bits(one, many), "thread count does not change the bits", m, k, n);
    if (k % 8 == 0 && g_same_as_lanes) {
        check(same_bits(ref, one),
              f16 ? "f16 blocked equals the 4-column kernels" : "f32 blocked equals the 4-column kernels", m, k, n);
    }
}

}  // namespace

int main() {
    const int64_t shapes[][3] = {{12, 64, 8},     {13, 80, 11},   {37, 1280, 70}, {64, 80, 129},  {50, 588, 33},
                                 {100, 5476, 80}, {19, 5120, 40}, {7, 64, 16},    {200, 896, 150}};
    // Once with the CPU's own choice of tiles, once with the scalar fallback forced (the path of a CPU without AVX2)
    for (int forced = 0; forced < 2; ++forced) {
        tona::cpu::ops::detail::gemm_force_scalar(forced != 0);
        g_same_as_lanes = forced == 0;
        for (const auto& s : shapes) {
            for (int mode = 0; mode < 3; ++mode) {
                for (int f16 = 0; f16 < 2; ++f16) run_case(s[0], s[1], s[2], mode >= 1, mode == 2, f16 != 0);
            }
        }
    }
    tona::cpu::ops::detail::gemm_force_scalar(false);
    if (g_failures == 0) std::printf("gemm_dot: ok\n");
    return g_failures == 0 ? 0 : 1;
}
