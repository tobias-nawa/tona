// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kolibri 1.1 CUDA sliding-window attention kernels (window 513, full 128-dim NeoX RoPE, f16 ring KV).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/ops.h"

namespace tona::cuda::kolibri {

// Precompute 64 inverse RoPE frequencies once on device so pow() runs once at load instead of per token/head.
static __global__ void k_kolibri_init_inv_freq(double* out, float base) {
    const int i = threadIdx.x;
    if (i < 64) out[i] = pow(static_cast<double>(base), -2.0 * static_cast<double>(i) / 128.0);
}

struct SlidingPrepArgs {
    float* q;             // [nb, nh, 128] in-place RMSNorm + NeoX RoPE
    const float* q_norm;  // [128]
    const float* k;       // [nb, nkv, 128]
    const float* k_norm;  // [128]
    const float* v;       // [nb, nkv, 128]
    __half* ring;         // [rcap, 2, nkv, 128]
    const kern::StepParams* step;
    const double* inv_freq;  // [64] precomputed base^(-2*i/128)
    int nh;
    int nkv;
    int rcap;
    float eps;
};

__device__ __forceinline__ void head_rmsnorm_neox_128(const float* in, const float* w, float* s_x, int pos, float eps,
                                                      const double* inv_freq) {
    const int tid = threadIdx.x;  // 0..127
    const float v = in[tid];
    float ss = v * v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float wsum[4];
    if ((tid & 31) == 0) wsum[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        const float tot = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        wsum[0] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();
    s_x[tid] = v * wsum[0] * (w ? w[tid] : 1.0f);
    __syncthreads();
    if (tid < 64) {
        const double ang = static_cast<double>(pos) * inv_freq[tid];
        double s = 0.0, c = 0.0;
        sincos(ang, &s, &c);
        const double x0 = static_cast<double>(s_x[tid]);
        const double x1 = static_cast<double>(s_x[tid + 64]);
        s_x[tid] = static_cast<float>(x0 * c - x1 * s);
        s_x[tid + 64] = static_cast<float>(x0 * s + x1 * c);
    }
    __syncthreads();
}

// Grid: (nh + nkv, nb), blockDim = 128.
// Blocks [0, nh) normalize+RoPE Q in place; blocks [nh, nh+nkv) normalize+RoPE K and store K,V to ring.
static __global__ void k_kolibri_sliding_prep(SlidingPrepArgs a) {
    const int blk = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = a.step->pos + b;
    __shared__ float s_x[128];

    if (blk < a.nh) {
        float* qh = a.q + (static_cast<int64_t>(b) * a.nh + blk) * 128;
        head_rmsnorm_neox_128(qh, a.q_norm, s_x, pos, a.eps, a.inv_freq);
        qh[tid] = s_x[tid];
        return;
    }
    const int kh = blk - a.nh;
    const float* kin = a.k + (static_cast<int64_t>(b) * a.nkv + kh) * 128;
    const float* vin = a.v + (static_cast<int64_t>(b) * a.nkv + kh) * 128;
    head_rmsnorm_neox_128(kin, a.k_norm, s_x, pos, a.eps, a.inv_freq);
    const int slot = pos % a.rcap;
    const int64_t base_off = (static_cast<int64_t>(slot) * 2 * a.nkv) * 128;
    a.ring[base_off + static_cast<int64_t>(kh) * 128 + tid] = __float2half_rn(s_x[tid]);
    a.ring[base_off + static_cast<int64_t>(a.nkv + kh) * 128 + tid] = __float2half_rn(vin[tid]);
}

constexpr int kKolibriAttnSplitsDefault = 16;
constexpr int kKolibriAttnSplitsMax = 64;

struct SlidingAttnArgs {
    const float* q;      // [nb, nh, 128]
    const __half* ring;  // [rcap, 2, nkv, 128]
    float* part_o;       // [nb, nh, splits, 128]
    float* part_m;       // [nb, nh, splits]
    float* part_l;       // [nb, nh, splits]
    float* out;          // [nb, nh, 128]
    const kern::StepParams* step;
    int nh;
    int nkv;
    int win;
    int rcap;
    int splits;
    float scale;
};

// GQA-12 shared-KV split-K causal windowed attention over [max(0, t - win + 1), t] (at most 513 keys).
// Grid: (nkv, nb, splits), blockDim = 384 (12 warps share each 16-row KV tile in smem).
static __global__ void k_kolibri_sliding_attn_s1(SlidingAttnArgs a) {
    constexpr int kTile = 16;
    const int kvh = blockIdx.x, b = blockIdx.y, sp = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gqa = a.nh / a.nkv, qh = kvh * gqa + warp;
    const bool valid = warp < gqa;
    const int t_cur = a.step->pos + b;
    const int t0 = max(0, t_cur - a.win + 1);
    const int len = t_cur - t0 + 1;
    const int chunk = (len + a.splits - 1) / a.splits;
    const int s0 = t0 + sp * chunk;
    const int s1 = min(t_cur + 1, s0 + chunk);

    float qr[4] = {}, acc[4] = {};
    if (valid) {
        const float4 q4 =
            *reinterpret_cast<const float4*>(a.q + (static_cast<int64_t>(b) * a.nh + qh) * 128 + lane * 4);
        qr[0] = q4.x * a.scale, qr[1] = q4.y * a.scale, qr[2] = q4.z * a.scale, qr[3] = q4.w * a.scale;
    }
    float m_max = -INFINITY, l_sum = 0.0f;
    __shared__ __half s_k[kTile][128], s_v[kTile][128];

    for (int bt = s0; bt < s1; bt += kTile) {
        const int cnt = min(kTile, s1 - bt);
        for (int idx = threadIdx.x; idx < cnt * 32; idx += blockDim.x) {
            const int r = idx >> 5, c4 = (idx & 31) * 4;
            const int slot = (bt + r) % a.rcap;
            const int64_t base = (static_cast<int64_t>(slot) * 2 * a.nkv) * 128 + c4;
            *reinterpret_cast<uint2*>(&s_k[r][c4]) =
                *reinterpret_cast<const uint2*>(a.ring + base + static_cast<int64_t>(kvh) * 128);
            *reinterpret_cast<uint2*>(&s_v[r][c4]) =
                *reinterpret_cast<const uint2*>(a.ring + base + static_cast<int64_t>(a.nkv + kvh) * 128);
        }
        __syncthreads();
        if (valid) {
            for (int r = 0; r < cnt; ++r) {
                const uint2 kv = *reinterpret_cast<const uint2*>(&s_k[r][lane * 4]);
                const float2 ka = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
                const float2 kb = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
                float dot = fmaf(qr[0], ka.x, fmaf(qr[1], ka.y, fmaf(qr[2], kb.x, qr[3] * kb.y)));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                const float nm = fmaxf(m_max, dot);
                const float al = (m_max == -INFINITY) ? 0.0f : expf(m_max - nm);
                const float pw = expf(dot - nm);
                l_sum = l_sum * al + pw;
                m_max = nm;
                const uint2 vv = *reinterpret_cast<const uint2*>(&s_v[r][lane * 4]);
                const float2 va = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
                const float2 vb = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
                acc[0] = fmaf(pw, va.x, acc[0] * al);
                acc[1] = fmaf(pw, va.y, acc[1] * al);
                acc[2] = fmaf(pw, vb.x, acc[2] * al);
                acc[3] = fmaf(pw, vb.y, acc[3] * al);
            }
        }
        __syncthreads();
    }
    if (!valid) return;
    const int64_t ps = (static_cast<int64_t>(b) * a.nh + qh) * a.splits + sp;
    if (lane == 0) {
        a.part_m[ps] = m_max;
        a.part_l[ps] = l_sum;
    }
    *reinterpret_cast<float4*>(a.part_o + ps * 128 + lane * 4) = make_float4(acc[0], acc[1], acc[2], acc[3]);
}

// Combine `splits` partial softmax outputs -> out [nb, nh, 128]. Grid: (nh, nb), blockDim = 128.
static __global__ void k_kolibri_attn_split_s2(const float* part_o, const float* part_m, const float* part_l,
                                               float* out, int nh, int splits) {
    const int qh = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int64_t base = (static_cast<int64_t>(b) * nh + qh) * splits;
    float m_max = -INFINITY;
    for (int sp = 0; sp < splits; ++sp) m_max = fmaxf(m_max, part_m[base + sp]);
    float l_sum = 0.0f, acc = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
        const float ms = part_m[base + sp];
        if (ms == -INFINITY) continue;
        const float w = expf(ms - m_max);
        l_sum += part_l[base + sp] * w;
        acc = fmaf(part_o[(base + sp) * 128 + tid], w, acc);
    }
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out[(static_cast<int64_t>(b) * nh + qh) * 128 + tid] = acc * inv;
}

}  // namespace tona::cuda::kolibri
