// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// gemm_q_gu (Q4_K gate and up GEMM with the SwiGLU in the epilogue) against the three separate stages: gate and up
// through gemm_q into f32, then launch_swiglu16. The f16 output must be equal in every bit, for token counts around the
// tile sizes (64 and 128 tokens), column counts that do not fill the last tile of 64 and two K lengths. Skips (exit 0)
// when the device has no kernel for it.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "backends/hip/kernels/gemm/gemm.h"
#include "backends/hip/kernels/prefill_kernels.h"

using namespace tona::gpu;

namespace {

constexpr uint32_t Q4_K = 12;
constexpr int Q4_K_BLOCK_BYTES = 144, Q4_K_BLOCK_VALUES = 256;

template <class T>
T* dev_copy(const std::vector<T>& v) {
    T* p = nullptr;
    if (hipMalloc(&p, v.size() * sizeof(T)) != hipSuccess) std::exit(2);
    if (hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice) != hipSuccess) std::exit(2);
    return p;
}

struct Shape {
    int ff, k;
    std::vector<int> tokens;  // per expert
};

// Differing values of the output of the fused kernel against the separate stages
size_t run_shape(const Shape& sh, std::mt19937& rng) {
    const int experts = (int)sh.tokens.size();
    const int64_t rb = (int64_t)(sh.k / Q4_K_BLOCK_VALUES) * Q4_K_BLOCK_BYTES;
    std::vector<int64_t> off(experts + 1, 0);
    for (int e = 0; e < experts; e++) off[e + 1] = off[e] + sh.tokens[e];
    const int64_t rows = off[experts];
    std::vector<uint8_t> hw((size_t)experts * 2 * sh.ff * rb);
    for (auto& b : hw) b = (uint8_t)rng();
    std::vector<_Float16> hx((size_t)rows * sh.k);
    for (auto& v : hx) v = (_Float16)(((int)(rng() & 255) - 128) / 64.0f);
    uint8_t* dw = dev_copy(hw);
    _Float16* dx = dev_copy(hx);
    float *dg = nullptr, *du = nullptr;
    _Float16 *dref = nullptr, *dfus = nullptr;
    const size_t cells = (size_t)rows * sh.ff;
    if (hipMalloc(&dg, cells * 4) || hipMalloc(&du, cells * 4) || hipMalloc(&dref, cells * 2) ||
        hipMalloc(&dfus, cells * 2))
        std::exit(2);
    std::vector<GemmQSeg> sep;
    std::vector<GemmQGuSeg> fus;
    for (int e = 0; e < experts; e++) {
        const uint8_t* wg = dw + (size_t)e * 2 * sh.ff * rb;
        const int t = sh.tokens[e];
        sep.push_back({dx + off[e] * sh.k, wg, dg + off[e] * sh.ff, t, sh.ff, sh.k, sh.k, sh.ff, rb});
        sep.push_back(
            {dx + off[e] * sh.k, wg + (size_t)sh.ff * rb, du + off[e] * sh.ff, t, sh.ff, sh.k, sh.k, sh.ff, rb});
        fus.push_back(
            {dx + off[e] * sh.k, wg, wg + (size_t)sh.ff * rb, dfus + off[e] * sh.ff, t, sh.ff, sh.k, sh.k, sh.ff, rb});
    }
    gemm_q(Q4_K, sep.data(), (int)sep.size());
    launch_swiglu16({dg, du, dref, 0, rows, sh.ff}, nullptr);
    gemm_q_gu(fus.data(), (int)fus.size());
    if (hipDeviceSynchronize() != hipSuccess) std::exit(2);
    std::vector<_Float16> r(cells), f(cells);
    (void)hipMemcpy(r.data(), dref, cells * 2, hipMemcpyDeviceToHost);
    (void)hipMemcpy(f.data(), dfus, cells * 2, hipMemcpyDeviceToHost);
    size_t diff = 0;
    for (size_t i = 0; i < cells; i++) {
        uint16_t rb_bits = 0, fb_bits = 0;
        std::memcpy(&rb_bits, &r[i], sizeof(rb_bits));
        std::memcpy(&fb_bits, &f[i], sizeof(fb_bits));
        diff += rb_bits != fb_bits;
    }
    (void)hipFree(dw), (void)hipFree(dx), (void)hipFree(dg), (void)hipFree(du), (void)hipFree(dref),
        (void)hipFree(dfus);
    return diff;
}

}  // namespace

int main() {
    if (!gemm_q_gu_ok(Q4_K, Q4_K, 512, 2048)) {
        std::puts("gemm_q_gu: no kernel on this device, skipped");
        return 0;
    }
    std::mt19937 rng(5);
    const std::vector<Shape> shapes = {
        {512, 2048, {1, 17, 63, 64, 65, 95, 96, 127, 128, 129, 300, 960}},  // wide and narrow tiles, partial last tiles
        {200, 256, {5, 130, 70, 96}},  // 200 columns: the last tile of 64 is partial
        {64, 512, {33, 128, 129}},
    };
    int failed = 0;
    for (const Shape& sh : shapes) {
        const size_t diff = run_shape(sh, rng);
        std::printf("ff %d k %d, %zu experts: %zu values differ\n", sh.ff, sh.k, sh.tokens.size(), diff);
        failed += diff != 0;
    }
    return failed ? 1 : 0;
}
