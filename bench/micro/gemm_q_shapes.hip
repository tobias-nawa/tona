// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The expert GEMM (gemm_q) at the shapes of Ornith's prefill: gate/up (512 rows, K 2048) and down (2048 rows, K 512),
// per quantization type, E experts of T tokens each; TFLOPS from the shapes. Random weights (the speed does not depend
// on the values). Usage: gemm_q_shapes [reps]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "backends/hip/kernels/gemm/gemm.h"

static void ck(hipError_t e, int line) {
    if (e != hipSuccess) {
        std::printf("hip error %s at line %d\n", hipGetErrorString(e), line);
        std::exit(1);
    }
}
#define CK(x) ck((x), __LINE__)

using namespace tona;

// Bytes per row of a type with K values: Q4_K 144 per 256, Q6_K 210 per 256
static int64_t row_bytes(uint32_t type, int k) { return (int64_t)(k / 256) * (type == 12 ? 144 : 210); }

static double run_case(uint32_t type, int rows, int k, int experts, int tokens, int reps) {
    const int64_t rb = row_bytes(type, k);
    std::mt19937 rng(7);
    std::vector<uint8_t> hw((size_t)experts * rows * rb);
    for (auto& b : hw) b = (uint8_t)rng();
    std::vector<_Float16> hx((size_t)experts * tokens * k);
    for (auto& v : hx) v = (_Float16)(((int)(rng() & 255) - 128) / 256.0f);
    uint8_t* dw;
    _Float16* dx;
    float* dy;
    CK(hipMalloc(&dw, hw.size())), CK(hipMalloc(&dx, hx.size() * 2)),
        CK(hipMalloc(&dy, (size_t)experts * tokens * rows * 4));
    CK(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    std::vector<gpu::GemmQSeg> segs;
    for (int e = 0; e < experts; e++)
        segs.push_back({dx + (size_t)e * tokens * k, dw + (size_t)e * rows * rb, dy + (size_t)e * tokens * rows, tokens,
                        rows, k, k, rows, rb});
    gpu::gemm_q(type, segs.data(), experts);
    CK(hipDeviceSynchronize());
    std::vector<double> ms;
    for (int r = 0; r < reps; r++) {
        const auto t0 = std::chrono::steady_clock::now();
        gpu::gemm_q(type, segs.data(), experts);
        CK(hipDeviceSynchronize());
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    CK(hipFree(dw)), CK(hipFree(dx)), CK(hipFree(dy));
    return ms[ms.size() / 2];
}

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 7;
    struct Case {
        const char* name;
        uint32_t type;
        int rows, k;
    };
    const Case cases[] = {{"gate/up Q4_K (512 x 2048)", 12, 512, 2048},
                          {"down Q4_K (2048 x 512)", 12, 2048, 512},
                          {"down Q6_K (2048 x 512)", 14, 2048, 512}};
    for (const int tokens : {960, 240}) {
        for (const auto& c : cases) {
            const int experts = argc > 2 ? std::atoi(argv[2]) : 64;  // one launch holds up to 64 segments
            const double ms = run_case(c.type, c.rows, c.k, experts, tokens, reps);
            const double flop = 2.0 * experts * tokens * c.rows * c.k;
            std::printf("%-26s %4d experts x %4d tokens: %8.3f ms %6.2f TFLOPS\n", c.name, experts, tokens, ms,
                        flop / ms / 1e9);
            std::fflush(stdout);
        }
    }
    return 0;
}
