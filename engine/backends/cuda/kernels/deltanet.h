// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Gated DeltaNet recurrent step types, device activation helpers, and host launch declarations
// (kernels/tu/deltanet.cu).
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"
#include "base/env.h"

namespace tona::cuda::kern {

struct DeltaNetArgs {
    const float* q;        // [nb, k_heads, S]
    const float* k;        // [nb, k_heads, S]
    const float* v;        // [nb, v_heads, S]
    const float* z;        // [nb, v_heads, S]
    const float* beta;     // [nb, v_heads]
    const float* alpha;    // [nb, v_heads]
    const float* dt_bias;  // [v_heads]
    const float* a_log;    // [v_heads]
    const float* norm_w;   // [S]
    float* state;          // [v_heads, S, S]
    float* out;            // [nb, v_heads, S]
    int k_heads;
    int v_heads;
    int head_dim;
    int nb;
    float eps;
    bool use_sigmoid_gate = false;
    int8_t* out_xq = nullptr;    // optional [nb, v_heads * S] fused Q8_1 output (head_dim == 128)
    Q8Meta* out_meta = nullptr;  // optional [nb, v_heads * (S / 32)] fused Q8_1 metadata
};

__device__ __forceinline__ float dn_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float dn_softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

__device__ __forceinline__ float dn_silu(float x) { return x / (1.0f + expf(-x)); }

// Blocks per V head: the smallest of 1, 2, 4 that gives at least two blocks per SM (the one-block kernel runs v_heads
// blocks, 32 to 48 here, and leaves SMs idle on a large GPU). TONA_DN_SPLIT=1, 2, 4 or 8 sets it (1: the one-block
// kernel).
inline int dn_split(int v_heads) {
    static const int forced = static_cast<int>(env::integer("TONA_DN_SPLIT", 0));
    if (forced > 0) return forced;
    static const int sms = [] {
        int dev = 0, n = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
            return 0;
        return n;
    }();
    int split = 1;
    while (split < 4 && v_heads * split < 2 * sms) split *= 2;
    return split;
}

void launch_deltanet(const DeltaNetArgs& a, cudaStream_t st);
void launch_deltanet_replay(const DeltaNetArgs& a, cudaStream_t st);
void launch_deltanet_gen(const DeltaNetArgs& a, cudaStream_t st);

}  // namespace tona::cuda::kern
