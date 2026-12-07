// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Gated DeltaNet recurrent step (B = 1, 4, 8) matching engine/cpu/ref_ops.cpp::deltanet_recurrence.
// Keeps state rows in registers across B tokens to reduce GDDR7/L2 state traffic by Bx while staying exact.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace tona::cuda_m0 {

struct DeltaNetArgs {
    const float* q;        // [B, k_heads, S]
    const float* k;        // [B, k_heads, S]
    const float* v;        // [B, v_heads, S]
    const float* z;        // [B, v_heads, S]
    const float* beta;     // [B, v_heads]
    const float* alpha;    // [B, v_heads]
    const float* dt_bias;  // [v_heads]
    const float* a_log;    // [v_heads]
    const float* norm_w;   // [S]
    float* state;          // [v_heads, S, S] (st[vi * S + ki])
    float* out;            // [B, v_heads, S]
    int k_heads;
    int v_heads;
    int head_dim;  // S = 128
    int nb;
    float eps;
};

__device__ __forceinline__ float dn_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float dn_softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

__device__ __forceinline__ float dn_silu(float x) { return x / (1.0f + expf(-x)); }

template <int S, int NB>
__device__ __forceinline__ void deltanet_norm_gate(const DeltaNetArgs& a, int vh, const float (&s_out)[NB][S]) {
    __shared__ float wsum[4];
    for (int b = 0; b < NB; ++b) {
        float v = 0.0f;
        if (threadIdx.x < S) {
            v = s_out[b][threadIdx.x];
            float ss = v * v;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
            if ((threadIdx.x & 31) == 0) wsum[threadIdx.x / 32] = ss;
        }
        __syncthreads();
        if (threadIdx.x < S) {
            const float inv = rsqrtf((wsum[0] + wsum[1] + wsum[2] + wsum[3]) / static_cast<float>(S) + a.eps);
            const float nw = a.norm_w ? a.norm_w[threadIdx.x] : 1.0f;
            const float z = a.z[(b * a.v_heads + vh) * S + threadIdx.x];
            a.out[(b * a.v_heads + vh) * S + threadIdx.x] = v * inv * nw * dn_silu(z);
        }
        __syncthreads();
    }
}

// One block per V head (256 threads = 8 warps). Each warp handles S/8 = 16 vi rows; 32 lanes x float4 = 128 ki.
template <int S, int NB>
__global__ void k_deltanet_step(DeltaNetArgs a) {
    const int vh = blockIdx.x;
    if (vh >= a.v_heads) return;
    const int kh = vh % a.k_heads;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const float qscale = rsqrtf(static_cast<float>(S));

    __shared__ float s_q[NB][S];
    __shared__ float s_k[NB][S];
    __shared__ float s_v[NB][S];
    __shared__ float s_alpha[NB];
    __shared__ float s_beta[NB];
    __shared__ float s_out[NB][S];

    for (int b = 0; b < NB; ++b) {
        if (threadIdx.x < S) {
            s_q[b][threadIdx.x] = a.q[(b * a.k_heads + kh) * S + threadIdx.x];
            s_k[b][threadIdx.x] = a.k[(b * a.k_heads + kh) * S + threadIdx.x];
            s_v[b][threadIdx.x] = a.v[(b * a.v_heads + vh) * S + threadIdx.x];
        }
        if (threadIdx.x == 0) {
            const float raw_a = a.alpha[b * a.v_heads + vh] + a.dt_bias[vh];
            s_alpha[b] = expf(dn_softplus(raw_a) * a.a_log[vh]);
            s_beta[b] = dn_sigmoid(a.beta[b * a.v_heads + vh]);
        }
    }
    __syncthreads();

    float4* st_head = reinterpret_cast<float4*>(a.state + static_cast<int64_t>(vh) * S * S);
    constexpr int kRowsPerWarp = S / 8;
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int vi = warp * kRowsPerWarp + r;
        float4 row = st_head[vi * 32 + lane];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const float al = s_alpha[b];
            row.x *= al;
            row.y *= al;
            row.z *= al;
            row.w *= al;
            const float4 kv = reinterpret_cast<const float4*>(s_k[b])[lane];
            float sk = row.x * kv.x + row.y * kv.y + row.z * kv.z + row.w * kv.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sk += __shfl_xor_sync(0xFFFFFFFFu, sk, off);
            const float dlt = (s_v[b][vi] - sk) * s_beta[b];
            row.x = fmaf(kv.x, dlt, row.x);
            row.y = fmaf(kv.y, dlt, row.y);
            row.z = fmaf(kv.z, dlt, row.z);
            row.w = fmaf(kv.w, dlt, row.w);
            const float4 qv = reinterpret_cast<const float4*>(s_q[b])[lane];
            float ov = row.x * qv.x + row.y * qv.y + row.z * qv.z + row.w * qv.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ov += __shfl_xor_sync(0xFFFFFFFFu, ov, off);
            if (lane == 0) s_out[b][vi] = ov * qscale;
        }
        st_head[vi * 32 + lane] = row;
    }
    __syncthreads();
    deltanet_norm_gate<S, NB>(a, vh, s_out);
}

inline void launch_deltanet(const DeltaNetArgs& a) {
    if (a.nb == 1) {
        k_deltanet_step<128, 1><<<a.v_heads, 256>>>(a);
    } else if (a.nb == 4) {
        k_deltanet_step<128, 4><<<a.v_heads, 256>>>(a);
    } else {
        k_deltanet_step<128, 8><<<a.v_heads, 256>>>(a);
    }
}

}  // namespace tona::cuda_m0
