// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Split-K FlashDecoding GQA attention on Tona int8 KV layout, plus fused RMSNorm+RoPE and SiLU-mul kernels.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace tona::cuda_m0 {

struct AttnArgs {
    const float* q;     // [n_head, head_dim]
    const uint8_t* kv;  // [ctx, kv_row_bytes]: per kvh K(hd int8)+V(hd int8), then scales[n_kv][2][hd/32]
    float* part_o;      // [n_head, n_splits, head_dim]
    float* part_ml;     // [n_head, n_splits, 2] -> (max, lsum)
    float* out;         // [n_head, head_dim]
    int n_head;
    int n_kv;
    int head_dim;
    int ctx;
    int n_splits;
};

template <int HD, int TileC>
__device__ __forceinline__ void gqa_stage_tile(const AttnArgs& a, int kvh, int base, int cnt, float (&s_k)[TileC][HD],
                                               float (&s_v)[TileC][HD]) {
    constexpr int kScales = HD / 32;
    const int64_t kv_row_bytes = static_cast<int64_t>(a.n_kv) * (2 * HD + 2 * kScales * 4);
    for (int idx = threadIdx.x; idx < cnt * 32; idx += blockDim.x) {
        const int t = idx >> 5;
        const int seg = idx & 31;
        const uint8_t* row = a.kv + static_cast<int64_t>(base + t) * kv_row_bytes;
        const int8_t* kc = reinterpret_cast<const int8_t*>(row) + kvh * 2 * HD + seg * 8;
        const int8_t* vc = kc + HD;
        const float* sc = reinterpret_cast<const float*>(row + a.n_kv * 2 * HD) + kvh * 2 * kScales;
        const float ks = sc[seg >> 2];
        const float vs = sc[kScales + (seg >> 2)];
        const uint2 kpack = *reinterpret_cast<const uint2*>(kc);
        const uint2 vpack = *reinterpret_cast<const uint2*>(vc);
        const int8_t* kb = reinterpret_cast<const int8_t*>(&kpack);
        const int8_t* vb = reinterpret_cast<const int8_t*>(&vpack);
        float* dk = &s_k[t][seg * 8];
        float* dv = &s_v[t][seg * 8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dk[i] = static_cast<float>(kb[i]) * ks;
            dv[i] = static_cast<float>(vb[i]) * vs;
        }
    }
}

// Stage 1: one block per (kvh, split). All threads cooperatively stage 8 KV cells into SMEM once per KV group,
// then each warp scores one Q head (32 lanes x 8 dims = 256) with zero redundant int8->f32 conversions.
template <int HD, int TileC>
__global__ void k_gqa_split(AttnArgs a) {
    constexpr int kElemsPerLane = HD / 32;
    const int kvh = blockIdx.y;
    const int split = blockIdx.x;
    const int group = a.n_head / a.n_kv;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;

    const int qh = kvh * group + warp;
    const float qscale = rsqrtf(static_cast<float>(HD));
    float qr[kElemsPerLane];
    float acc[kElemsPerLane];
    const float* qptr = a.q + static_cast<int64_t>(qh) * HD + lane * kElemsPerLane;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        qr[i] = qptr[i] * qscale;
        acc[i] = 0.0f;
    }

    const int cells_per_split = (a.ctx + a.n_splits - 1) / a.n_splits;
    const int c0 = split * cells_per_split;
    const int c1 = min(a.ctx, c0 + cells_per_split);

    __shared__ float s_k[TileC][HD];
    __shared__ float s_v[TileC][HD];

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int base = c0; base < c1; base += TileC) {
        const int cnt = min(TileC, c1 - base);
        gqa_stage_tile<HD, TileC>(a, kvh, base, cnt, s_k, s_v);
        __syncthreads();

        for (int t = 0; t < cnt; ++t) {
            const float4 k0 = reinterpret_cast<const float4*>(&s_k[t][lane * 8])[0];
            const float4 k1 = reinterpret_cast<const float4*>(&s_k[t][lane * 8])[1];
            float dot = qr[0] * k0.x + qr[1] * k0.y + qr[2] * k0.z + qr[3] * k0.w + qr[4] * k1.x + qr[5] * k1.y +
                        qr[6] * k1.z + qr[7] * k1.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

            float p = 0.0f;
            if (dot > m_max) {
                const float alpha = (m_max == -INFINITY) ? 0.0f : __expf(m_max - dot);
                l_sum = l_sum * alpha + 1.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] *= alpha;
                m_max = dot;
                p = 1.0f;
            } else {
                p = __expf(dot - m_max);
                l_sum += p;
            }
            const float4 v0 = reinterpret_cast<const float4*>(&s_v[t][lane * 8])[0];
            const float4 v1 = reinterpret_cast<const float4*>(&s_v[t][lane * 8])[1];
            acc[0] = fmaf(p, v0.x, acc[0]);
            acc[1] = fmaf(p, v0.y, acc[1]);
            acc[2] = fmaf(p, v0.z, acc[2]);
            acc[3] = fmaf(p, v0.w, acc[3]);
            acc[4] = fmaf(p, v1.x, acc[4]);
            acc[5] = fmaf(p, v1.y, acc[5]);
            acc[6] = fmaf(p, v1.z, acc[6]);
            acc[7] = fmaf(p, v1.w, acc[7]);
        }
        __syncthreads();
    }

    float* po = a.part_o + (static_cast<int64_t>(qh) * a.n_splits + split) * HD + lane * kElemsPerLane;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) po[i] = acc[i];
    if (lane == 0) {
        float* pml = a.part_ml + (static_cast<int64_t>(qh) * a.n_splits + split) * 2;
        pml[0] = m_max;
        pml[1] = l_sum;
    }
}

// Stage 2: combine partial split outputs per Q head (one block of HD threads per Q head).
template <int HD>
__global__ void k_gqa_combine(AttnArgs a) {
    const int qh = blockIdx.x;
    const int d = threadIdx.x;
    if (qh >= a.n_head || d >= HD) return;
    float m_max = -INFINITY;
    for (int s = 0; s < a.n_splits; ++s) {
        const float ms = a.part_ml[(qh * a.n_splits + s) * 2];
        m_max = fmaxf(m_max, ms);
    }
    float l_sum = 0.0f;
    float out_v = 0.0f;
    for (int s = 0; s < a.n_splits; ++s) {
        const float ms = a.part_ml[(qh * a.n_splits + s) * 2];
        const float ls = a.part_ml[(qh * a.n_splits + s) * 2 + 1];
        if (ls == 0.0f) continue;
        const float w = expf(ms - m_max);
        l_sum += ls * w;
        out_v += a.part_o[(static_cast<int64_t>(qh) * a.n_splits + s) * HD + d] * w;
    }
    a.out[static_cast<int64_t>(qh) * HD + d] = (l_sum > 0.0f) ? (out_v / l_sum) : 0.0f;
}

inline void launch_gqa_decode(const AttnArgs& a) {
    const int group = a.n_head / a.n_kv;
    dim3 g1(a.n_splits, a.n_kv);
    k_gqa_split<256, 8><<<g1, group * 32>>>(a);
    k_gqa_combine<256><<<a.n_head, 256>>>(a);
}

struct RopeArgs {
    float* x;
    const float* w;
    int n_heads;
    int head_dim;
    int n_rot;
    int pos;
    float rope_base;
    float eps;
};

// Fused RMSNorm + partial NeoX-style RoPE per head (1 block of 256 threads per head).
__global__ void k_rmsnorm_rope(RopeArgs a) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    if (h >= a.n_heads || tid >= a.head_dim) return;
    float* xh = a.x + static_cast<int64_t>(h) * a.head_dim;
    const float v = xh[tid];
    float ss = v * v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float warp_ss[8];
    if ((tid & 31) == 0) warp_ss[tid / 32] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < a.head_dim / 32; ++i) tot += warp_ss[i];
        warp_ss[0] = rsqrtf(tot / static_cast<float>(a.head_dim) + a.eps);
    }
    __syncthreads();
    const float xn = v * warp_ss[0] * (a.w ? a.w[tid] : 1.0f);
    __shared__ float s_x[256];
    s_x[tid] = xn;
    __syncthreads();
    const int half = a.n_rot / 2;
    if (tid < half) {
        const float freq = powf(a.rope_base, -2.0f * static_cast<float>(tid) / static_cast<float>(a.n_rot));
        const float ang = static_cast<float>(a.pos) * freq;
        const float c = cosf(ang);
        const float s = sinf(ang);
        const float x0 = s_x[tid];
        const float x1 = s_x[tid + half];
        xh[tid] = x0 * c - x1 * s;
        xh[tid + half] = x0 * s + x1 * c;
    } else if (tid >= a.n_rot) {
        xh[tid] = xn;
    }
}

__global__ void k_silu_mul(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out,
                           int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

}  // namespace tona::cuda_m0
