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

#include "backend/cuda/device.h"
#include "backend/cuda/kernels/ik_moe.h"
#include "backend/cuda/kernels/matvec.h"
#include "cpu/ref_inkling_ops.h"
#include "model/gguf.h"
#include "model/quant.h"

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
    launch_ik_route(a, dsc.as<float>(), dky.as<float>(), nullptr);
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

}  // namespace

#include "test_cuda_ik_moe_block.h"

int main() {
    int fails = check_router(1) + check_router(5) + check_situ();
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
