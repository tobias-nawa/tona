// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The split DeltaNet state update (k_deltanet_128_rows + k_dn_norm_gate_128) against the one-block kernel
// (k_deltanet_128), bit for bit: state and output, NB = 1..8, with and without the output, 2, 4 and 8 blocks per V
// head. Needs the GPU, no model file.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backends/cuda/kernels/tu/deltanet_impl.h"

namespace {

using namespace tona::cuda::kern;

constexpr int kS = 128, kKHeads = 4, kVHeads = 8;

std::mt19937 rng(77);

std::vector<float> random_vec(size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

float* to_device(const std::vector<float>& v) {
    float* p = nullptr;
    cudaMalloc(&p, v.size() * 4);
    cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
    return p;
}

struct Case {
    int nb;
    bool state_only;
    bool sigmoid_gate;
};

struct Inputs {
    std::vector<float> q, k, v, z, beta, alpha, dt_bias, a_log, norm_w, state;
};

Inputs make_inputs(int nb) {
    return {random_vec((size_t)nb * kKHeads * kS, -1, 1),
            random_vec((size_t)nb * kKHeads * kS, -1, 1),
            random_vec((size_t)nb * kVHeads * kS, -1, 1),
            random_vec((size_t)nb * kVHeads * kS, -2, 2),
            random_vec((size_t)nb * kVHeads, -2, 2),
            random_vec((size_t)nb * kVHeads, -2, 2),
            random_vec(kVHeads, -1, 1),
            random_vec(kVHeads, -0.5f, -0.01f),
            random_vec(kS, 0.5f, 1.5f),
            random_vec((size_t)kVHeads * kS * kS, -0.2f, 0.2f)};
}

struct RunOut {
    std::vector<float> out, state;
    std::vector<int8_t> xq, xq_ref;
    std::vector<Q8Meta> meta, meta_ref;
};

// Runs the one-block kernel (split 1) or the split kernels; returns output, state, and fused Q8_1 buffers
template <int NB, bool SO>
RunOut run(const Inputs& in, int split, bool sigmoid) {
    float* d[10];
    const std::vector<float>* src[10] = {&in.q,     &in.k,       &in.v,     &in.z,      &in.beta,
                                         &in.alpha, &in.dt_bias, &in.a_log, &in.norm_w, &in.state};
    for (int i = 0; i < 10; ++i) d[i] = to_device(*src[i]);
    const size_t n_out = (size_t)NB * kVHeads * kS;
    const size_t n_sub = n_out / 32;
    float* dout = nullptr;
    int8_t *dxq = nullptr, *dxq_ref = nullptr;
    Q8Meta *dmeta = nullptr, *dmeta_ref = nullptr;
    cudaMalloc(&dout, n_out * 4);
    cudaMalloc(&dxq, n_out);
    cudaMalloc(&dxq_ref, n_out);
    cudaMalloc(&dmeta, n_sub * sizeof(Q8Meta));
    cudaMalloc(&dmeta_ref, n_sub * sizeof(Q8Meta));
    cudaMemset(dout, 0, n_out * 4);
    cudaMemset(dxq, 0, n_out);
    cudaMemset(dmeta, 0, n_sub * sizeof(Q8Meta));
    DeltaNetArgs a{d[0],
                   d[1],
                   d[2],
                   d[3],
                   d[4],
                   d[5],
                   d[6],
                   d[7],
                   d[8],
                   d[9],
                   dout,
                   kKHeads,
                   kVHeads,
                   kS,
                   NB,
                   1e-6f,
                   sigmoid,
                   SO ? nullptr : dxq,
                   SO ? nullptr : dmeta};
    if (split == 1)
        k_deltanet_128<NB, SO><<<kVHeads, 256>>>(a);
    else if (split == 2)
        launch_deltanet_split<NB, SO, 2>(a, nullptr);
    else if (split == 4)
        launch_deltanet_split<NB, SO, 4>(a, nullptr);
    else
        launch_deltanet_split<NB, SO, 8>(a, nullptr);
    if constexpr (!SO) launch_quantize_q8(dout, dxq_ref, dmeta_ref, kVHeads * kS, NB, nullptr);
    cudaDeviceSynchronize();
    RunOut r;
    r.out.assign(n_out, 0);
    r.state.assign(in.state.size(), 0);
    r.xq.assign(n_out, 0);
    r.xq_ref.assign(n_out, 0);
    r.meta.assign(n_sub, {});
    r.meta_ref.assign(n_sub, {});
    cudaMemcpy(r.out.data(), dout, n_out * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(r.state.data(), d[9], r.state.size() * 4, cudaMemcpyDeviceToHost);
    if constexpr (!SO) {
        cudaMemcpy(r.xq.data(), dxq, n_out, cudaMemcpyDeviceToHost);
        cudaMemcpy(r.xq_ref.data(), dxq_ref, n_out, cudaMemcpyDeviceToHost);
        cudaMemcpy(r.meta.data(), dmeta, n_sub * sizeof(Q8Meta), cudaMemcpyDeviceToHost);
        cudaMemcpy(r.meta_ref.data(), dmeta_ref, n_sub * sizeof(Q8Meta), cudaMemcpyDeviceToHost);
    }
    for (float* p : d) cudaFree(p);
    cudaFree(dout);
    cudaFree(dxq);
    cudaFree(dxq_ref);
    cudaFree(dmeta);
    cudaFree(dmeta_ref);
    return r;
}

bool q8_eq(const RunOut& r) {
    return std::memcmp(r.xq.data(), r.xq_ref.data(), r.xq.size()) == 0 &&
           std::memcmp(r.meta.data(), r.meta_ref.data(), r.meta.size() * sizeof(Q8Meta)) == 0;
}

template <int NB, bool SO>
int check(bool sigmoid) {
    const Inputs in = make_inputs(NB);
    const RunOut r1 = run<NB, SO>(in, 1, sigmoid);
    int fails = (!SO && !q8_eq(r1)) ? 1 : 0;
    if (fails) std::printf("NB %d split 1 fused q8 DIFFERS\n", NB);
    for (const int split : {2, 4, 8}) {
        const RunOut r = run<NB, SO>(in, split, sigmoid);
        const bool same_state = std::memcmp(r.state.data(), r1.state.data(), r.state.size() * 4) == 0;
        const bool same_out = SO || std::memcmp(r.out.data(), r1.out.data(), r.out.size() * 4) == 0;
        const bool same_q8 = SO || q8_eq(r);
        if (same_state && same_out && same_q8) continue;
        ++fails;
        std::printf("NB %d state_only %d gate %s split %d: state %d output %d q8 %d\n", NB, SO,
                    sigmoid ? "sigmoid" : "silu", split, same_state, same_out, same_q8);
    }
    return fails;
}

template <int NB>
int check_nb() {
    return check<NB, false>(false) + check<NB, false>(true) + check<NB, true>(false);
}

}  // namespace

int main() {
    const int fails = check_nb<1>() + check_nb<2>() + check_nb<3>() + check_nb<4>() + check_nb<5>() + check_nb<6>() +
                      check_nb<7>() + check_nb<8>();
    std::printf("deltanet split: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
