// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The summation order of the F32 and F16 GEMM: eight partial sums over k in steps of 8 (one fused multiply-add per
// step), the fixed horizontal sum, the k % 8 tail one unfused product at a time, then the bias (the order written in
// cpu/ops/gemm_neon.h). The reference below computes it with scalar fmaf.
// - Every build: for k a multiple of 8 the reference equals the bits of gemm_f16 / gemm_f32, which are the AVX2 kernels
//   on x86 and the NEON kernels on arm64. That ties the NEON order to the x86 kernels.
// - arm64 builds: the reference equals gemm_f16 / gemm_f32 for every k, with bias, accumulate, odd m and n, and any
//   thread count, which the scalar loops of the old arm64 path did not.
// One command on a Mac proves it: ctest --test-dir <build> -R gemm_neon --output-on-failure
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cpu/ops/gemm_f16.h"
#include "gguf/quant.h"

namespace {

using namespace tona;
using namespace tona::cpu::ops;

int g_failures = 0;

void check(bool ok, const char* msg, int64_t m, int64_t k, int64_t n) {
    if (!ok) {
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

// lane j of the 8 partial sums, summed as the kernels do
float ref_dot(const float* a, const float* w, int64_t k) {
    float p[8] = {};
    int64_t i = 0;
    for (; i + 7 < k; i += 8)
        for (int j = 0; j < 8; ++j) p[j] = std::fmaf(a[i + j], w[i + j], p[j]);
    float s[4];
    for (int l = 0; l < 4; ++l) s[l] = p[l] + p[l + 4];
    const float t0 = s[0] + s[2], t1 = s[1] + s[3];
    float acc = t0 + t1;
    for (; i < k; ++i) {
        volatile float prod = a[i] * w[i];  // rounded before the add: no fusing
        acc = acc + prod;
    }
    return acc;
}

struct Case {
    int64_t m, k, n;
    bool bias, accumulate;
    int threads;
};

void run_case(const Case& c, bool tail_bitwise) {
    const auto a = noise(static_cast<size_t>(c.m * c.k), 1);
    const auto w32 = noise(static_cast<size_t>(c.n * c.k), 2);
    const auto bias = noise(static_cast<size_t>(c.n), 3);
    const auto init = noise(static_cast<size_t>(c.m * c.n), 4);
    std::vector<uint16_t> w16(w32.size());
    std::vector<float> w16f(w32.size());
    for (size_t i = 0; i < w32.size(); ++i) {
        w16[i] = fp32_to_fp16(w32[i]);
        w16f[i] = fp16_to_fp32(w16[i]);
    }
    std::vector<float> expect32(init), expect16(init), got32(init), got16(init);
    for (int64_t r = 0; r < c.m; ++r)
        for (int64_t j = 0; j < c.n; ++j) {
            const float d32 = ref_dot(&a[r * c.k], &w32[j * c.k], c.k);
            const float d16 = ref_dot(&a[r * c.k], &w16f[j * c.k], c.k);
            float& e32 = expect32[r * c.n + j];
            float& e16 = expect16[r * c.n + j];
            if (c.accumulate)
                e32 += d32, e16 += d16;
            else
                e32 = c.bias ? d32 + bias[j] : d32, e16 = c.bias ? d16 + bias[j] : d16;
        }
    GemmF32Args f32{a.data(),  w32.data(),  c.bias ? bias.data() : nullptr, got32.data(), c.m, c.k, c.n,
                    c.threads, c.accumulate};
    GemmF16Args f16{a.data(),  w16.data(),  c.bias ? bias.data() : nullptr, got16.data(), c.m, c.k, c.n,
                    c.threads, c.accumulate};
    gemm_f32(f32);
    gemm_f16(f16);
    if (tail_bitwise || c.k % 8 == 0) {
        check(std::memcmp(got32.data(), expect32.data(), got32.size() * 4) == 0, "f32 bits", c.m, c.k, c.n);
        check(std::memcmp(got16.data(), expect16.data(), got16.size() * 4) == 0, "f16 bits", c.m, c.k, c.n);
    }
}

}  // namespace

int main() {
#if defined(__aarch64__) && defined(__ARM_NEON)
    constexpr bool kBitwiseTail = true;  // the NEON kernels define the tail
#else
    constexpr bool kBitwiseTail = false;  // the x86 kernels leave the fusing of the tail to the compiler
#endif
    for (int64_t m : {1, 2, 3, 5, 12, 13, 70})
        for (int64_t k : {8, 16, 72, 256, 1280})
            for (int64_t n : {1, 3, 4, 7, 20}) run_case({m, k, n, false, false, 1}, kBitwiseTail);
    for (int64_t k : {1, 5, 9, 31, 33, 257})
        for (int64_t m : {1, 4, 13}) run_case({m, k, 6, true, false, 1}, kBitwiseTail);
    run_case({13, 64, 9, true, true, 1}, kBitwiseTail);
    run_case({13, 64, 9, false, true, 3}, kBitwiseTail);
    // the blocks of A: more rows than one block holds at this k, and the thread count must not change a bit
    run_case({700, 1280, 33, true, false, 1}, kBitwiseTail);
    run_case({700, 1280, 33, true, false, 4}, kBitwiseTail);
    run_case({300, 1283, 17, true, false, 4}, kBitwiseTail);
    if (g_failures) return 1;
    std::puts("gemm_neon: ok");
    return 0;
}
