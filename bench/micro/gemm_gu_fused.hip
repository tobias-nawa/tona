// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Times gemm_q_gu (Q4_K gate and up GEMM with the SwiGLU in the epilogue) against the three separate stages (gate and
// up through gemm_q into f32, then k_swiglu16) at the expert shapes of Ornith's prefill and compares the f16 output bit
// for bit. Usage: gemm_gu_fused [reps]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "backends/hip/kernels/gemm/gemm.h"
#include "backends/hip/kernels/prefill_kernels.h"

using namespace tona::gpu;

namespace {

constexpr int FF = 512, K = 2048, EXPERTS = 64;
constexpr int64_t ROW_BYTES = (K / 256) * 144;  // Q4_K: 144 bytes per 256 values

struct Buffers {
    uint8_t* w = nullptr;
    _Float16 *x = nullptr, *act = nullptr, *ref = nullptr;
    float *g = nullptr, *u = nullptr;
};

double median_ms(const std::vector<double>& v) {
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    return s[s.size() / 2];
}

template <class F>
double time_ms(F&& f, hipEvent_t e0, hipEvent_t e1) {
    (void)hipEventRecord(e0);
    f();
    (void)hipEventRecord(e1);
    (void)hipEventSynchronize(e1);
    float ms = 0;
    (void)hipEventElapsedTime(&ms, e0, e1);
    return ms;
}

// cnt tokens per expert; returns the printed result line
void run_mix(const char* name, const std::vector<int>& cnt, int reps, std::mt19937& rng) {
    std::vector<int64_t> off(EXPERTS + 1, 0);
    for (int e = 0; e < EXPERTS; e++) off[e + 1] = off[e] + cnt[e];
    const int64_t rows = off[EXPERTS];
    std::vector<uint8_t> hw((size_t)EXPERTS * 2 * FF * ROW_BYTES);
    for (auto& b : hw) b = (uint8_t)rng();
    std::vector<_Float16> hx((size_t)rows * K);
    for (auto& v : hx) v = (_Float16)(((int)(rng() & 255) - 128) / 64.0f);
    Buffers b;
    const size_t cells = (size_t)rows * FF;
    (void)hipMalloc(&b.w, hw.size()), (void)hipMalloc(&b.x, hx.size() * 2), (void)hipMalloc(&b.g, cells * 4);
    (void)hipMalloc(&b.u, cells * 4), (void)hipMalloc(&b.act, cells * 2), (void)hipMalloc(&b.ref, cells * 2);
    (void)hipMemcpy(b.w, hw.data(), hw.size(), hipMemcpyHostToDevice);
    (void)hipMemcpy(b.x, hx.data(), hx.size() * 2, hipMemcpyHostToDevice);
    std::vector<GemmQSeg> sep;
    std::vector<GemmQGuSeg> fus;
    for (int e = 0; e < EXPERTS; e++) {
        const uint8_t* wg = b.w + (size_t)e * 2 * FF * ROW_BYTES;
        const uint8_t* wu = wg + (size_t)FF * ROW_BYTES;
        sep.push_back({b.x + off[e] * K, wg, b.g + off[e] * FF, cnt[e], FF, K, K, FF, ROW_BYTES});
        sep.push_back({b.x + off[e] * K, wu, b.u + off[e] * FF, cnt[e], FF, K, K, FF, ROW_BYTES});
        fus.push_back({b.x + off[e] * K, wg, wu, b.act + off[e] * FF, cnt[e], FF, K, K, FF, ROW_BYTES});
    }
    auto separate = [&] {
        gemm_q(12, sep.data(), (int)sep.size());
        launch_swiglu16({b.g, b.u, b.ref, 0, rows, FF}, nullptr);
    };
    auto fused = [&] { gemm_q_gu(fus.data(), (int)fus.size()); };
    separate(), fused();
    (void)hipDeviceSynchronize();
    std::vector<_Float16> r(cells), f(cells);
    (void)hipMemcpy(r.data(), b.ref, cells * 2, hipMemcpyDeviceToHost);
    (void)hipMemcpy(f.data(), b.act, cells * 2, hipMemcpyDeviceToHost);
    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0), (void)hipEventCreate(&e1);
    std::vector<double> ts, tf;
    for (int i = 0; i < reps; i++) ts.push_back(time_ms(separate, e0, e1)), tf.push_back(time_ms(fused, e0, e1));
    const double s = median_ms(ts), t = median_ms(tf);
    std::printf("%-26s rows %6lld: separate %.3f ms, fused %.3f ms (%.1f%% less), output %s\n", name, (long long)rows,
                s, t, 100.0 * (1 - t / s), std::memcmp(r.data(), f.data(), cells * 2) == 0 ? "IDENTICAL" : "DIFFERS");
    (void)hipFree(b.w), (void)hipFree(b.x), (void)hipFree(b.g), (void)hipFree(b.u), (void)hipFree(b.act),
        (void)hipFree(b.ref);
}

}  // namespace

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 15;
    if (!gemm_q_gu_ok(12, 12, FF, K)) {
        std::puts("gemm_q_gu: no kernel on this device");
        return 0;
    }
    std::mt19937 rng(11);
    std::vector<int> ragged(EXPERTS);
    for (auto& c : ragged) c = 1 + (int)(rng() % 1500);
    run_mix("960 tokens per expert", std::vector<int>(EXPERTS, 960), reps, rng);
    run_mix("240 tokens per expert", std::vector<int>(EXPERTS, 240), reps, rng);
    run_mix("ragged 1 to 1,500", ragged, reps, rng);
    run_mix("60 tokens per expert", std::vector<int>(EXPERTS, 60), reps, rng);
    return 0;
}
