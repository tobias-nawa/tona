// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling MoE pieces (kernels/ik_moe.h and the expert matvecs of kernels/matvec.h) against the CPU reference at the
// model's shapes (d 2304, 128 experts, 8 used, expert width 1152, fused gate+up): the router against
// ref::route_sigmoid_eps (with a forced tie), SITU against ref::situ, and the whole expert block with the weight types
// of several layers of the file. The GPU quantizes every matvec input to int8 per 32 values; the CPU side of the
// block test does the same on the same values, so the comparison isolates the kernels. Needs the GPU, no model file.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/inkling/ik_moe.h"
#include "backends/cuda/kernels/matvec.h"
#include "gguf/gguf.h"
#include "gguf/quant.h"
#include "models/inkling/ref/ref_inkling_ops.h"

namespace {

using namespace tona::cuda;
std::mt19937 rng(31);
constexpr int kD = 2304, kExperts = 128, kUsed = 8, kFf = 1152;

std::vector<float> random_vec(size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

template <class T>
DevBuf upload(const std::vector<T>& v) {
    DevBuf b(std::max<size_t>(v.size() * sizeof(T), 4));
    cuda_check(cudaMemcpy(b.raw(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return b;
}

template <class T>
std::vector<T> download(const DevBuf& b, size_t n) {
    std::vector<T> v(n);
    cuda_check(cudaMemcpy(v.data(), b.raw(), n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

int check_router(int n_tok) {
    auto router = random_vec((size_t)kExperts * kD, -0.05f, 0.05f);
    std::copy(router.begin() + 5 * kD, router.begin() + 6 * kD, router.begin() + 9 * kD);  // experts 5 and 9 tie
    auto bias = random_vec(kExperts, -0.1f, 0.1f);
    bias[9] = bias[5];
    const auto x = random_vec((size_t)n_tok * kD, -2, 2);
    DevBuf dx = upload(x), dr = upload(router), db = upload(bias), de((size_t)n_tok * kUsed * 4),
           dw((size_t)n_tok * kUsed * 4);
    IkRouteArgs a{dx.as<float>(), dr.as<float>(), db.as<float>(), de.as<int>(), dw.as<float>(), kD, kExperts,
                  kUsed,          n_tok,          1e-20f,         8.0f};
    DevBuf dsc((size_t)n_tok * kExperts * 4), dky((size_t)n_tok * kExperts * 4);
    launch_ik_route(a, dsc.as<float>(), dky.as<float>(), nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize(), "route");
    const auto ge = download<int>(de, (size_t)n_tok * kUsed);
    const auto gw = download<float>(dw, (size_t)n_tok * kUsed);
    int fails = 0;
    double worst = 0;
    for (int t = 0; t < n_tok; ++t) {
        std::vector<float> logits(kExperts);
        for (int e = 0; e < kExperts; ++e) {
            double acc = 0;
            for (int i = 0; i < kD; ++i) acc += (double)router[(size_t)e * kD + i] * x[(size_t)t * kD + i];
            logits[e] = (float)acc;
        }
        const auto ref = tona::ref::route_sigmoid_eps(logits, bias.data(), kUsed, 1e-20f, 8.0f);
        for (int u = 0; u < kUsed; ++u) {
            fails += ge[(size_t)t * kUsed + u] != ref.experts[(size_t)u];
            worst = std::max(worst, (double)std::fabs(gw[(size_t)t * kUsed + u] - ref.weights[(size_t)u]));
        }
    }
    if (worst > 1e-5) ++fails;
    std::printf("router, %d tokens: %d expert mismatches, worst weight error %.2e, %s\n", n_tok, fails, worst,
                fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}

// The row GEMM of the wide passes (BF16 and float weights, rows not a multiple of 128, tokens not a multiple of 8);
// `spike` puts a few huge values in x (the massive activations of a real pass)
int check_rowgemm(bool bf16, int rows, int n_tok, int d = kD, float spike = 0) {
    auto w = random_vec((size_t)rows * d, -0.5f, 0.5f);
    auto x = random_vec((size_t)n_tok * d, -2, 2);
    for (size_t i = 0; spike != 0 && i < x.size(); i += 97) x[i] *= spike;
    std::vector<uint16_t> wb(w.size());
    for (size_t i = 0; i < w.size(); ++i) {  // BF16: the top 16 bits of the float, rounded to nearest even
        uint32_t u;
        std::memcpy(&u, &w[i], 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        wb[i] = (uint16_t)(u >> 16);
        const uint32_t back = (uint32_t)wb[i] << 16;
        if (bf16) std::memcpy(&w[i], &back, 4);
    }
    DevBuf dw = bf16 ? upload(wb) : upload(w), dx = upload(x), dy((size_t)n_tok * rows * 4);
    DevBuf dpart(kIkRowPartFloats * 4);  // the split-K partial sums
    const IkRowShape sh{d, rows, n_tok, dpart.as<float>()};
    if (bf16)
        launch_ik_rowgemm<true>(dw.raw(), dx.as<float>(), dy.as<float>(), sh, nullptr);
    else
        launch_ik_rowgemm<false>(dw.raw(), dx.as<float>(), dy.as<float>(), sh, nullptr);
    cuda_check(cudaDeviceSynchronize(), "rowgemm");
    const auto y = download<float>(dy, (size_t)n_tok * rows);
    double worst = 0;
    for (int t = 0; t < n_tok; ++t)
        for (int r = 0; r < rows; ++r) {
            double acc = 0, mag = 0;
            for (int i = 0; i < d; ++i) {
                const double term = (double)w[(size_t)r * d + i] * x[(size_t)t * d + i];
                acc += term, mag += std::fabs(term);
            }
            worst = std::max(worst, std::fabs(y[(size_t)t * rows + r] - acc) / mag);
        }
    // BF16 weights are exact in the BF16 mma; F32 weights are split in two parts (16 bits), so about 8e-6 per term
    const double bound = bf16 ? 2e-6 : 1e-5;
    std::printf("row GEMM %s, %d rows, %d tokens, d %d%s: worst error relative to the sum of |terms| %.2e, %s\n",
                bf16 ? "BF16" : "float", rows, n_tok, d, spike != 0 ? ", spikes" : "", worst,
                worst < bound ? "ok" : "FAILED");
    return worst < bound ? 0 : 1;
}

int check_situ() {
    const int n_work = 16;
    const auto gu = random_vec((size_t)n_work * 2 * kFf, -12, 12);
    DevBuf dgu = upload(gu), dact((size_t)n_work * kFf * 4);
    k_ik_situ<<<(n_work * kFf + 255) / 256, 256>>>(dgu.as<float>(), dact.as<float>(), kFf, n_work, 4.0f, 25.0f);
    cuda_check(cudaDeviceSynchronize(), "situ");
    const auto got = download<float>(dact, (size_t)n_work * kFf);
    double worst = 0;
    for (int w = 0; w < n_work; ++w)
        for (int j = 0; j < kFf; ++j) {
            const float ref =
                tona::ref::situ(gu[(size_t)w * 2 * kFf + j], gu[(size_t)w * 2 * kFf + kFf + j], 4.0f, 25.0f);
            worst = std::max(worst, (double)std::fabs(got[(size_t)w * kFf + j] - ref) / (std::fabs(ref) + 1e-3));
        }
    std::printf("SITU, %d vectors: worst relative error %.2e, %s\n", n_work, worst, worst < 2e-6 ? "ok" : "FAILED");
    return worst < 2e-6 ? 0 : 1;
}

int check_router_bf16(int n_tok) {
    auto router = random_vec((size_t)kExperts * kD, -0.05f, 0.05f);
    std::vector<uint16_t> rb(router.size());
    for (size_t i = 0; i < router.size(); ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &router[i], 4);
        u &= 0xFFFF0000u;
        std::memcpy(&router[i], &u, 4);
        rb[i] = static_cast<uint16_t>(u >> 16);
    }
    const auto bias = random_vec(kExperts, -0.1f, 0.1f), x = random_vec((size_t)n_tok * kD, -2, 2);
    DevBuf dx = upload(x), dr = upload(router), drb = upload(rb), db = upload(bias);
    DevBuf de0((size_t)n_tok * kUsed * 4), dw0((size_t)n_tok * kUsed * 4);
    DevBuf de1((size_t)n_tok * kUsed * 4), dw1((size_t)n_tok * kUsed * 4);
    DevBuf dsc((size_t)n_tok * kExperts * 4), dky((size_t)n_tok * kExperts * 4);
    IkRouteArgs a0{dx.as<float>(), dr.as<float>(), db.as<float>(), de0.as<int>(), dw0.as<float>(), kD, kExperts,
                   kUsed,          n_tok,          1e-20f,         8.0f};
    IkRouteArgs a1 = a0;
    a1.router = nullptr, a1.router_bf16 = drb.as<__nv_bfloat16>(), a1.experts = de1.as<int>(),
    a1.weights = dw1.as<float>();
    launch_ik_route(a0, dsc.as<float>(), dky.as<float>(), nullptr, nullptr);
    launch_ik_route(a1, dsc.as<float>(), dky.as<float>(), nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize(), "route bf16");
    const auto e0 = download<int>(de0, (size_t)n_tok * kUsed), e1 = download<int>(de1, (size_t)n_tok * kUsed);
    const auto w0 = download<float>(dw0, (size_t)n_tok * kUsed), w1 = download<float>(dw1, (size_t)n_tok * kUsed);
    const bool ok = e0 == e1 && (n_tok <= 8 ? w0 == w1 : true);
    std::printf("router BF16, %d tokens: %s\n", n_tok, ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

}  // namespace

#include "test_cuda_ik_moe_block.h"

int main() {
    int fails = check_router(1) + check_router(5) + check_router(37) + check_router(200) + check_situ();
    fails += check_router_bf16(1) + check_router_bf16(5) + check_router_bf16(37);
    fails += check_rowgemm(true, 384, 37) + check_rowgemm(false, 24, 200) + check_rowgemm(true, 200, 9) +
             check_rowgemm(true, 288, 512) + check_rowgemm(true, 32, 512) + check_rowgemm(true, 384, 1100) +
             check_rowgemm(false, 64, 512) + check_rowgemm(false, 128, 512);
    for (const bool bf : {true, false})  // the shapes of a real 512-token pass (528 tokens with the loop's 16), edges
        for (const int rows : {24, 32, 64, 65, 128, 384})
            for (const int n : {1, 63, 65, 528})
                for (const int d : {64, 2304, 4608}) fails += check_rowgemm(bf, rows, n, d, 1e3f);
    fails += check_block({19, 20, "IQ1_S gate_up, IQ4_NL down (layers 0 to 2 use Q2_0 down)"});
    fails += check_block({19, 42, "IQ1_S gate_up, Q2_0 down"});
    fails += check_block({16, 20, "IQ2_XXS gate_up, IQ4_NL down"});
    fails += check_block({17, 20, "IQ2_XS gate_up, IQ4_NL down"});
    fails += check_block({22, 20, "IQ2_S gate_up, IQ4_NL down"});
    fails += check_block({18, 20, "IQ3_XXS gate_up, IQ4_NL down"});
    fails += check_block({21, 20, "IQ3_S gate_up, IQ4_NL down"});
    std::printf(fails ? "test_cuda_ik_moe: %d FAILED\n" : "test_cuda_ik_moe: ok\n", fails);
    return fails ? 1 : 0;
}
