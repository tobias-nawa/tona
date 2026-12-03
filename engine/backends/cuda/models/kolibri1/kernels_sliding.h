// Kolibri 1.1 CUDA sliding-window attention kernels (window 513, full 128-dim NeoX RoPE, f16 ring KV).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/ops.h"

namespace tona::cuda::kolibri {

struct SlidingPrepArgs {
    float* q;             // [nb, nh, 128] in-place RMSNorm + NeoX RoPE
    const float* q_norm;  // [128]
    const float* k;       // [nb, nkv, 128]
    const float* k_norm;  // [128]
    const float* v;       // [nb, nkv, 128]
    __half* ring;         // [rcap, 2, nkv, 128]
    const kern::StepParams* step;
    int nh;
    int nkv;
    int rcap;
    float eps;
    float base;
};

__device__ __forceinline__ void head_rmsnorm_neox_128(const float* in, const float* w, float* s_x, int pos, float eps,
                                                      float base) {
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
        const double inv_f = pow(static_cast<double>(base), -2.0 * static_cast<double>(tid) / 128.0);
        const double ang = static_cast<double>(pos) * inv_f;
        const double c = cos(ang);
        const double s = sin(ang);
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
        head_rmsnorm_neox_128(qh, a.q_norm, s_x, pos, a.eps, a.base);
        qh[tid] = s_x[tid];
        return;
    }
    const int kh = blk - a.nh;
    const float* kin = a.k + (static_cast<int64_t>(b) * a.nkv + kh) * 128;
    const float* vin = a.v + (static_cast<int64_t>(b) * a.nkv + kh) * 128;
    head_rmsnorm_neox_128(kin, a.k_norm, s_x, pos, a.eps, a.base);
    const int slot = pos % a.rcap;
    const int64_t base_off = (static_cast<int64_t>(slot) * 2 * a.nkv) * 128;
    a.ring[base_off + static_cast<int64_t>(kh) * 128 + tid] = __float2half_rn(s_x[tid]);
    a.ring[base_off + static_cast<int64_t>(a.nkv + kh) * 128 + tid] = __float2half_rn(vin[tid]);
}

struct SlidingAttnArgs {
    const float* q;      // [nb, nh, 128]
    const __half* ring;  // [rcap, 2, nkv, 128]
    float* out;          // [nb, nh, 128]
    const kern::StepParams* step;
    int nh;
    int nkv;
    int win;
    int rcap;
    float scale;
};

// Causal windowed attention over [max(0, t - win + 1), t] (at most 513 keys).
// Grid: (nh, nb), blockDim = 32 (1 warp per head; 4 dims per lane = 128 dims).
static __global__ void k_kolibri_sliding_attn(SlidingAttnArgs a) {
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;
    const int kvh = qh / (a.nh / a.nkv);
    const int t_cur = a.step->pos + b;
    const int t0 = max(0, t_cur - a.win + 1);

    const float* qp = a.q + (static_cast<int64_t>(b) * a.nh + qh) * 128 + lane * 4;
    float qr[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < 4; ++i) qr[i] = qp[i] * a.scale;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (int t = t0; t <= t_cur; ++t) {
        const int slot = t % a.rcap;
        const int64_t base_off = (static_cast<int64_t>(slot) * 2 * a.nkv) * 128;
        const __half2* kh =
            reinterpret_cast<const __half2*>(a.ring + base_off + static_cast<int64_t>(kvh) * 128 + lane * 4);
        const __half2* vh =
            reinterpret_cast<const __half2*>(a.ring + base_off + static_cast<int64_t>(a.nkv + kvh) * 128 + lane * 4);
        float dot = 0.0f;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2 kf = __half22float2(kh[p]);
            dot = fmaf(qr[2 * p], kf.x, fmaf(qr[2 * p + 1], kf.y, dot));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float p = 0.0f;
        if (dot > m_max) {
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - dot);
            l_sum = l_sum * alpha + 1.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] *= alpha;
            m_max = dot;
            p = 1.0f;
        } else {
            p = expf(dot - m_max);
            l_sum += p;
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const float2 vf = __half22float2(vh[q]);
            acc[2 * q] = fmaf(p, vf.x, acc[2 * q]);
            acc[2 * q + 1] = fmaf(p, vf.y, acc[2 * q + 1]);
        }
    }
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* op = a.out + (static_cast<int64_t>(b) * a.nh + qh) * 128 + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) op[i] = acc[i] * inv;
}

}  // namespace tona::cuda::kolibri
