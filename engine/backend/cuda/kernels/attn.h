// Split-K FlashDecoding GQA attention on F16 KV cache reading dynamic step->pos on GPU for CUDA Graph execution.
// Fixed split count guarantees bit-identical attention output for position p regardless of pass width nb = 1..8.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backend/cuda/kernels/ops.h"

namespace tona::cuda::kern {

constexpr int kAttnSplits = 16;

struct AttnDecodeArgs {
    const float* q;      // [nb, n_head, head_dim]
    const __half* kv_k;  // [max_ctx, n_kv, head_dim]
    const __half* kv_v;  // [max_ctx, n_kv, head_dim]
    const StepParams* step;
    float* part_o;   // [nb, n_head, kAttnSplits, head_dim]
    float* part_ml;  // [nb, n_head, kAttnSplits, 2]
    float* out;      // [nb, n_head, head_dim]
    int n_head;
    int n_kv;
    int head_dim;
    int nb;
};

template <int HD, int TileC>
__device__ __forceinline__ void stage_f16_tile(const AttnDecodeArgs& a, int kvh, int base, int cnt,
                                               float (&s_k)[TileC][HD], float (&s_v)[TileC][HD]) {
    constexpr int kVecs = HD / 8;  // 8 halfs = 16 bytes (uint4)
    for (int idx = threadIdx.x; idx < cnt * kVecs; idx += blockDim.x) {
        const int t = idx / kVecs;
        const int v = idx % kVecs;
        const int64_t row_off = (static_cast<int64_t>(base + t) * a.n_kv + kvh) * HD + v * 8;
        const uint4 kp = *reinterpret_cast<const uint4*>(a.kv_k + row_off);
        const uint4 vp = *reinterpret_cast<const uint4*>(a.kv_v + row_off);
        const uint32_t ku[4] = {kp.x, kp.y, kp.z, kp.w};
        const uint32_t vu[4] = {vp.x, vp.y, vp.z, vp.w};
        float* dk = &s_k[t][v * 8];
        float* dv = &s_v[t][v * 8];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&ku[p]));
            const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vu[p]));
            dk[2 * p] = kf.x;
            dk[2 * p + 1] = kf.y;
            dv[2 * p] = vf.x;
            dv[2 * p + 1] = vf.y;
        }
    }
}

template <int HD, int TileC>
__global__ void k_gqa_split_256(AttnDecodeArgs a) {
    constexpr int kElems = HD / 32;
    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int b = blockIdx.z;
    const int group = a.n_head / a.n_kv;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int qh = kvh * group + warp;
    const float qscale = rsqrtf(static_cast<float>(HD));

    float qr[kElems];
    float acc[kElems];
    const float* qptr = a.q + (static_cast<int64_t>(b) * a.n_head + qh) * HD + lane * kElems;
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
        qr[i] = qptr[i] * qscale;
        acc[i] = 0.0f;
    }

    const int ctx_b = a.step->pos + b + 1;
    const int per_split = (ctx_b + kAttnSplits - 1) / kAttnSplits;
    const int c0 = split * per_split;
    const int c1 = min(ctx_b, c0 + per_split);

    __shared__ float s_k[TileC][HD];
    __shared__ float s_v[TileC][HD];
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int base = c0; base < c1; base += TileC) {
        const int cnt = min(TileC, c1 - base);
        stage_f16_tile<HD, TileC>(a, kvh, base, cnt, s_k, s_v);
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
                const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - dot);
                l_sum = l_sum * alpha + 1.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] *= alpha;
                m_max = dot;
                p = 1.0f;
            } else {
                p = expf(dot - m_max);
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

    const int64_t slot = (static_cast<int64_t>(b) * a.n_head + qh) * kAttnSplits + split;
    float* po = a.part_o + slot * HD + lane * kElems;
#pragma unroll
    for (int i = 0; i < kElems; ++i) po[i] = acc[i];
    if (lane == 0) {
        a.part_ml[slot * 2] = m_max;
        a.part_ml[slot * 2 + 1] = l_sum;
    }
}

static __global__ void k_gqa_combine_256(AttnDecodeArgs a) {
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;
    if (qh >= a.n_head || d >= 256) return;
    const int64_t base = (static_cast<int64_t>(b) * a.n_head + qh) * kAttnSplits;
    float m_max = -INFINITY;
    for (int s = 0; s < kAttnSplits; ++s) m_max = fmaxf(m_max, a.part_ml[(base + s) * 2]);
    float l_sum = 0.0f;
    float out_v = 0.0f;
    for (int s = 0; s < kAttnSplits; ++s) {
        const float ls = a.part_ml[(base + s) * 2 + 1];
        if (ls == 0.0f) continue;
        const float w = expf(a.part_ml[(base + s) * 2] - m_max);
        l_sum += ls * w;
        out_v += a.part_o[(base + s) * 256 + d] * w;
    }
    a.out[(static_cast<int64_t>(b) * a.n_head + qh) * 256 + d] = (l_sum > 0.0f) ? (out_v / l_sum) : 0.0f;
}

// General fallback for non-256 head_dim (e.g. synthetic tiny qwen35moe models).
static __global__ void k_gqa_gen(AttnDecodeArgs a) {
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    if (qh >= a.n_head || threadIdx.x != 0) return;
    const int hd = a.head_dim;
    const int kvh = qh / (a.n_head / a.n_kv);
    const int ctx_b = a.step->pos + b + 1;
    const float qscale = rsqrtf(static_cast<float>(hd));
    const float* qp = a.q + (static_cast<int64_t>(b) * a.n_head + qh) * hd;
    float* op = a.out + (static_cast<int64_t>(b) * a.n_head + qh) * hd;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (int i = 0; i < hd; ++i) op[i] = 0.0f;
    for (int c = 0; c < ctx_b; ++c) {
        const int64_t off = (static_cast<int64_t>(c) * a.n_kv + kvh) * hd;
        float dot = 0.0f;
        for (int i = 0; i < hd; ++i) dot += qp[i] * __half2float(a.kv_k[off + i]);
        dot *= qscale;
        float p = 0.0f;
        if (dot > m_max) {
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - dot);
            l_sum = l_sum * alpha + 1.0f;
            for (int i = 0; i < hd; ++i) op[i] *= alpha;
            m_max = dot;
            p = 1.0f;
        } else {
            p = expf(dot - m_max);
            l_sum += p;
        }
        for (int i = 0; i < hd; ++i) op[i] = fmaf(p, __half2float(a.kv_v[off + i]), op[i]);
    }
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int i = 0; i < hd; ++i) op[i] *= inv;
}

inline void launch_gqa_decode(const AttnDecodeArgs& a, cudaStream_t st) {
    const int group = a.n_head / a.n_kv;
    if (a.head_dim == 256 && group <= 32) {
        dim3 g1(kAttnSplits, a.n_kv, a.nb);
        k_gqa_split_256<256, 8><<<g1, group * 32, 0, st>>>(a);
        dim3 g2(a.n_head, a.nb);
        k_gqa_combine_256<<<g2, 256, 0, st>>>(a);
        return;
    }
    dim3 g(a.n_head, a.nb);
    k_gqa_gen<<<g, 32, 0, st>>>(a);
}

}  // namespace tona::cuda::kern
