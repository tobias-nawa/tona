// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Gated DeltaNet recurrent step (S = 128 fast path + arbitrary S fallback) matching engine/cpu/ref_ops.cpp.
// Keeps state rows in registers across nb tokens (1..8) for bit-identity between B = 1 and B = 2..8.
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

template <int S, int NB>
__device__ __forceinline__ void dn_norm_gate_128(const DeltaNetArgs& a, int vh, const float (&s_out)[NB][S]) {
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
            const float g = a.use_sigmoid_gate ? dn_sigmoid(z) : dn_silu(z);
            const float yv = v * inv * nw * g;
            a.out[(b * a.v_heads + vh) * S + threadIdx.x] = yv;
            if (a.out_xq) {
                const int sub = (b * a.v_heads + vh) * (S >> 5) + (threadIdx.x >> 5);
                q8_quant_warp_sub(yv, threadIdx.x & 31, a.out_xq + static_cast<int64_t>(sub) * 32, a.out_meta + sub);
            }
        }
        __syncthreads();
    }
}

template <int NB, bool StateOnly = false>
__global__ void k_deltanet_128(DeltaNetArgs a) {
    constexpr int S = 128;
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
            if constexpr (!StateOnly) s_q[b][threadIdx.x] = a.q[(b * a.k_heads + kh) * S + threadIdx.x];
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
    for (int r = 0; r < S / 8; ++r) {
        const int vi = warp * (S / 8) + r;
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
            if constexpr (!StateOnly) {
                const float4 qv = reinterpret_cast<const float4*>(s_q[b])[lane];
                float ov = row.x * qv.x + row.y * qv.y + row.z * qv.z + row.w * qv.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) ov += __shfl_xor_sync(0xFFFFFFFFu, ov, off);
                if (lane == 0) s_out[b][vi] = ov * qscale;
            }
        }
        st_head[vi * 32 + lane] = row;
    }
    if constexpr (!StateOnly) {
        __syncthreads();
        dn_norm_gate_128<S, NB>(a, vh, s_out);
    }
}

// General fallback for non-128 head_dim (e.g. synthetic tiny qwen35moe models). One thread per V head.
static __global__ void k_deltanet_gen(DeltaNetArgs a) {
    const int vh = blockIdx.x;
    if (vh >= a.v_heads || threadIdx.x != 0) return;
    const int S = a.head_dim;
    const int kh = vh % a.k_heads;
    const float qscale = rsqrtf(static_cast<float>(S));
    float* st = a.state + static_cast<int64_t>(vh) * S * S;
    for (int b = 0; b < a.nb; ++b) {
        const float al = expf(dn_softplus(a.alpha[b * a.v_heads + vh] + a.dt_bias[vh]) * a.a_log[vh]);
        const float bt = dn_sigmoid(a.beta[b * a.v_heads + vh]);
        const float* qj = a.q + (b * a.k_heads + kh) * S;
        const float* kj = a.k + (b * a.k_heads + kh) * S;
        const float* vj = a.v + (b * a.v_heads + vh) * S;
        const float* zj = a.z + (b * a.v_heads + vh) * S;
        float* oj = a.out + (b * a.v_heads + vh) * S;
        float ss = 0.0f;
        for (int vi = 0; vi < S; ++vi) {
            float* row = st + vi * S;
            float sk = 0.0f;
            for (int ki = 0; ki < S; ++ki) {
                row[ki] *= al;
                sk += row[ki] * kj[ki];
            }
            const float dlt = (vj[vi] - sk) * bt;
            float ov = 0.0f;
            for (int ki = 0; ki < S; ++ki) {
                row[ki] = fmaf(kj[ki], dlt, row[ki]);
                ov += row[ki] * qj[ki];
            }
            const float o_val = ov * qscale;
            oj[vi] = o_val;
            ss += o_val * o_val;
        }
        const float inv = rsqrtf(ss / static_cast<float>(S) + a.eps);
        for (int vi = 0; vi < S; ++vi) {
            const float nw = a.norm_w ? a.norm_w[vi] : 1.0f;
            const float g = a.use_sigmoid_gate ? dn_sigmoid(zj[vi]) : dn_silu(zj[vi]);
            oj[vi] = oj[vi] * inv * nw * g;
        }
    }
}

// The state update of k_deltanet_128 split over SPLIT blocks per V head (rows are independent: each keeps its warp's
// shuffle reduction, so the values equal those of the one-block kernel bit for bit). The output rows go unnormalized to
// a.out; k_dn_norm_gate_128 then normalizes and gates them with the same arithmetic as dn_norm_gate_128.
template <int NB, bool StateOnly, int SPLIT>
__global__ void k_deltanet_128_rows(DeltaNetArgs a) {
    constexpr int S = 128;
    constexpr int RB = S / SPLIT;  // rows of this block
    const int vh = blockIdx.x / SPLIT;
    const int part = blockIdx.x % SPLIT;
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

    for (int b = 0; b < NB; ++b) {
        if (threadIdx.x < S) {
            if constexpr (!StateOnly) s_q[b][threadIdx.x] = a.q[(b * a.k_heads + kh) * S + threadIdx.x];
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
    for (int r = 0; r < RB / 8; ++r) {
        const int vi = part * RB + warp * (RB / 8) + r;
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
            if constexpr (!StateOnly) {
                const float4 qv = reinterpret_cast<const float4*>(s_q[b])[lane];
                float ov = row.x * qv.x + row.y * qv.y + row.z * qv.z + row.w * qv.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) ov += __shfl_xor_sync(0xFFFFFFFFu, ov, off);
                if (lane == 0) a.out[(b * a.v_heads + vh) * S + vi] = ov * qscale;
            }
        }
        st_head[vi * 32 + lane] = row;
    }
}

template <int NB>
__global__ void k_dn_norm_gate_128(DeltaNetArgs a) {
    constexpr int S = 128;
    const int vh = blockIdx.x;
    __shared__ float wsum[4];
    for (int b = 0; b < NB; ++b) {
        const float v = a.out[(b * a.v_heads + vh) * S + threadIdx.x];
        float ss = v * v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        if ((threadIdx.x & 31) == 0) wsum[threadIdx.x / 32] = ss;
        __syncthreads();
        const float inv = rsqrtf((wsum[0] + wsum[1] + wsum[2] + wsum[3]) / static_cast<float>(S) + a.eps);
        const float nw = a.norm_w ? a.norm_w[threadIdx.x] : 1.0f;
        const float z = a.z[(b * a.v_heads + vh) * S + threadIdx.x];
        const float g = a.use_sigmoid_gate ? dn_sigmoid(z) : dn_silu(z);
        const float yv = v * inv * nw * g;
        a.out[(b * a.v_heads + vh) * S + threadIdx.x] = yv;
        if (a.out_xq) {
            const int sub = (b * a.v_heads + vh) * (S >> 5) + (threadIdx.x >> 5);
            q8_quant_warp_sub(yv, threadIdx.x & 31, a.out_xq + static_cast<int64_t>(sub) * 32, a.out_meta + sub);
        }
        __syncthreads();
    }
}

template <int NB, bool StateOnly, int SPLIT>
inline void launch_deltanet_split(const DeltaNetArgs& a, cudaStream_t st) {
    k_deltanet_128_rows<NB, StateOnly, SPLIT><<<a.v_heads * SPLIT, 256, 0, st>>>(a);
    if constexpr (!StateOnly) k_dn_norm_gate_128<NB><<<a.v_heads, 128, 0, st>>>(a);
}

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

template <int NB, bool StateOnly>
inline void launch_deltanet_nb(const DeltaNetArgs& a, cudaStream_t st) {
    switch (dn_split(a.v_heads)) {
        case 2:
            return launch_deltanet_split<NB, StateOnly, 2>(a, st);
        case 4:
            return launch_deltanet_split<NB, StateOnly, 4>(a, st);
        case 8:
            return launch_deltanet_split<NB, StateOnly, 8>(a, st);
        default:
            k_deltanet_128<NB, StateOnly><<<a.v_heads, 256, 0, st>>>(a);
    }
}

template <bool StateOnly = false>
inline void launch_deltanet_impl(const DeltaNetArgs& a, cudaStream_t st) {
    if (a.head_dim != 128) {
        k_deltanet_gen<<<a.v_heads, 32, 0, st>>>(a);
        return;
    }
    switch (a.nb) {
        case 1:
            launch_deltanet_nb<1, StateOnly>(a, st);
            return;
        case 2:
            launch_deltanet_nb<2, StateOnly>(a, st);
            return;
        case 3:
            launch_deltanet_nb<3, StateOnly>(a, st);
            return;
        case 4:
            launch_deltanet_nb<4, StateOnly>(a, st);
            return;
        case 5:
            launch_deltanet_nb<5, StateOnly>(a, st);
            return;
        case 6:
            launch_deltanet_nb<6, StateOnly>(a, st);
            return;
        case 7:
            launch_deltanet_nb<7, StateOnly>(a, st);
            return;
        default:
            launch_deltanet_nb<8, StateOnly>(a, st);
            return;
    }
}

inline void launch_deltanet(const DeltaNetArgs& a, cudaStream_t st) { launch_deltanet_impl<false>(a, st); }

inline void launch_deltanet_replay(const DeltaNetArgs& a, cudaStream_t st) { launch_deltanet_impl<true>(a, st); }

}  // namespace tona::cuda::kern
