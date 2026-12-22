// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Multi-query depth mix for Inkling-2-Mini prefill (nq in 2..4): one block per token reads each state once for all nq
// queries (3-4x less HBM traffic than launching dim3(nq, tokens)), with optional fused post-RMSNorm.
// Included by runtime/inkling/kernels.hip.
#pragma once

namespace tona::gpu::inkling {
namespace {

__device__ __forceinline__ void mix_multi_reduce(const float (&ss)[kMaxStates], const float (&dot)[4][kMaxStates],
                                                 int ns, int nq, float (&wsum)[8][5 * kMaxStates]) {
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31;
    for (int s = 0; s < ns; s++) {
        float v = ss[s];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0) wsum[wave][s] = v;
        for (int q = 0; q < nq; q++) {
            float dv = dot[q][s];
            for (int off = 16; off > 0; off >>= 1) dv += __shfl_xor(dv, off, 32);
            if (lane == 0) wsum[wave][(q + 1) * kMaxStates + s] = dv;
        }
    }
}

__device__ __forceinline__ void mix_multi_softmax(const float (&wsum)[8][5 * kMaxStates], int ns, int nq, int d,
                                                  float (&inv)[kMaxStates], float (&prob)[4][kMaxStates]) {
    const float rsqrt_d = rsqrtf((float)d);
    for (int s = 0; s < ns; s++) {
        float tot = 0.0f;
        for (int w = 0; w < 8; w++) tot += wsum[w][s];
        inv[s] = rsqrtf(tot / (float)d + kDepthEps);
    }
    for (int q = 0; q < nq; q++) {
        float mx = -INFINITY, sum = 0.0f;
        for (int s = 0; s < ns; s++) {
            float tot = 0.0f;
            for (int w = 0; w < 8; w++) tot += wsum[w][(q + 1) * kMaxStates + s];
            const float p = tot * inv[s] * rsqrt_d;
            prob[q][s] = p;
            mx = fmaxf(mx, p);
        }
        for (int s = 0; s < ns; s++) sum += (prob[q][s] = expf(prob[q][s] - mx));
        for (int s = 0; s < ns; s++) prob[q][s] = (prob[q][s] / sum) * inv[s];
    }
}

__device__ __forceinline__ void mix_multi_norm(const DepthMix& a, const float (&ss2)[4], int t, int nq, int d4) {
    const int tid = (int)threadIdx.x;
    for (int q = 0; q < nq; q++) {
        if (!a.norm[q]) continue;
        const float f = rsqrtf(block_sum(ss2[q]) / (float)a.d + a.norm_eps);
        float4* const out4 = reinterpret_cast<float4*>(a.out + ((int64_t)t * nq + q) * a.d);
        const float4* const w4 = reinterpret_cast<const float4*>(a.norm[q]);
        for (int i = tid; i < d4; i += kThreads) {
            const float4 v = out4[i], w = w4[i];
            out4[i] = {v.x * f * w.x, v.y * f * w.y, v.z * f * w.z, v.w * f * w.w};
        }
    }
}

// spill-limit: tona::gpu::inkling::k_depth_mix_multi vgpr=0 sgpr=0 scratch=320: local array indexed at run time lives
// in scratch, no register spilled
__global__ void __launch_bounds__(kThreads) k_depth_mix_multi(DepthMix a) {
    __shared__ float inv[kMaxStates], prob[4][kMaxStates];
    __shared__ float wsum[8][5 * kMaxStates];
    const int d = a.d, d4 = d >> 2, ns = a.nb + 1, nq = a.nq, t = (int)blockIdx.x, tid = (int)threadIdx.x;
    const MixStates state{a.blocks + t * a.block_stride, a.cur + (int64_t)t * d, a.nb, d};
    float ss[kMaxStates] = {}, dot[4][kMaxStates] = {};
    for (int i = tid; i < d4; i += kThreads) {
        float4 qv[4];
        for (int q = 0; q < nq; q++) qv[q] = reinterpret_cast<const float4*>(a.queries + (int64_t)q * d)[i];
        for (int s = 0; s < ns; s++) {
            const float4 x = reinterpret_cast<const float4*>(state(s))[i];
            ss[s] += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
            for (int q = 0; q < nq; q++) dot[q][s] += x.x * qv[q].x + x.y * qv[q].y + x.z * qv[q].z + x.w * qv[q].w;
        }
    }
    mix_multi_reduce(ss, dot, ns, nq, wsum);
    __syncthreads();
    if (tid == 0) mix_multi_softmax(wsum, ns, nq, d, inv, prob);
    __syncthreads();
    float ss2[4] = {};
    for (int i = tid; i < d4; i += kThreads) {
        float4 acc[4] = {};
        for (int s = 0; s < ns; s++) {
            const float4 x = reinterpret_cast<const float4*>(state(s))[i];
            for (int q = 0; q < nq; q++) {
                const float w = prob[q][s];
                acc[q].x += w * x.x, acc[q].y += w * x.y, acc[q].z += w * x.z, acc[q].w += w * x.w;
            }
        }
        for (int q = 0; q < nq; q++) {
            reinterpret_cast<float4*>(a.out + ((int64_t)t * nq + q) * d)[i] = acc[q];
            if (a.norm[q])
                ss2[q] += acc[q].x * acc[q].x + acc[q].y * acc[q].y + acc[q].z * acc[q].z + acc[q].w * acc[q].w;
        }
    }
    mix_multi_norm(a, ss2, t, nq, d4);
}

}  // namespace
}  // namespace tona::gpu::inkling
