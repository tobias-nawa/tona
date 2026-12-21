// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Development tool: GFLOP/s of the F16 and F32 GEMMs on the shapes of the MinerU vision encoder.
//   bench_gemm <threads>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cpu/ops/gemm_f16.h"
#include "gguf/quant.h"

namespace {

using namespace tona::cpu::ops;

double seconds_per_call(int reps, auto&& call) {
    call();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) call();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
}

void f16_case(int64_t m, int64_t k, int64_t n, int threads) {
    std::vector<float> a(static_cast<size_t>(m * k), 0.5f), out(static_cast<size_t>(m * n));
    std::vector<uint16_t> w(static_cast<size_t>(n * k), tona::fp32_to_fp16(0.25f));
    GemmF16Args g;
    g.a = a.data(), g.w = w.data(), g.out = out.data(), g.m = m, g.k = k, g.n = n, g.n_threads = threads;
    const double s = seconds_per_call(5, [&] { gemm_f16(g); });
    std::printf("f16 m=%lld k=%lld n=%lld threads=%d: %.1f GFLOP/s\n", static_cast<long long>(m),
                static_cast<long long>(k), static_cast<long long>(n), threads, 2.0 * m * k * n / s / 1e9);
}

void f32_case(int64_t m, int64_t k, int64_t n, int threads) {
    std::vector<float> a(static_cast<size_t>(m * k), 0.5f), w(static_cast<size_t>(n * k), 0.25f),
        out(static_cast<size_t>(m * n));
    GemmF32Args g;
    g.a = a.data(), g.w = w.data(), g.out = out.data(), g.m = m, g.k = k, g.n = n, g.n_threads = threads;
    const double s = seconds_per_call(5, [&] { gemm_f32(g); });
    std::printf("f32 m=%lld k=%lld n=%lld threads=%d: %.1f GFLOP/s\n", static_cast<long long>(m),
                static_cast<long long>(k), static_cast<long long>(n), threads, 2.0 * m * k * n / s / 1e9);
}

}  // namespace

int main(int argc, char** argv) {
    const int threads = argc > 1 ? static_cast<int>(std::strtol(argv[1], nullptr, 10)) : 1;
    f16_case(1024, 1280, 1280, threads);
    f16_case(1024, 1280, 5120, threads);
    f16_case(1024, 5120, 1280, threads);
    f32_case(384, 80, 5476, threads);
    f32_case(384, 5476, 80, threads);
    return 0;
}
