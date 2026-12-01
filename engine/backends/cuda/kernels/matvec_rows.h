// BF16/F16 dense matvec for NB = 2..8 with R rows per block: the activation loads of an iteration serve R rows. The
// one-row k_matvec_f16_v8 loads NB x 32 bytes of activations per 16 bytes of weights and is bound by L1 at NB = 8
// (research/measurements/2026-11-29-cuda-drafter-kernels-3090ti.md). Bit-identical to k_matvec_f16_v8<IsBf16, THREADS,
// NB>: every row keeps its thread-to-element map, fmaf chain, butterfly and sum over warps.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/matvec_dense_fast.h"

namespace tona::cuda::kern {

template <bool IsBf16>
__device__ __forceinline__ void f16x8_to_f32(const uint4& wv, float (&wf)[8]) {
    const uint32_t u[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        if constexpr (IsBf16) {
            wf[2 * p] = __uint_as_float((u[p] & 0xFFFFu) << 16);
            wf[2 * p + 1] = __uint_as_float(u[p] & 0xFFFF0000u);
        } else {
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u[p]));
            wf[2 * p] = f2.x;
            wf[2 * p + 1] = f2.y;
        }
    }
}

template <bool IsBf16, int THREADS, int NB, int R>
__global__ void __launch_bounds__(THREADS) k_matvec_f16_v8_rows(MatvecArgs a) {
    const int row0 = blockIdx.x * R;
    const int tid = threadIdx.x;
    const int k8 = a.k >> 3;
    float acc[R][NB];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[r][b] = 0.0f;
    const uint4* wrow[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, a.out_rows - 1);
        wrow[r] = reinterpret_cast<const uint4*>(a.w + static_cast<int64_t>(row) * a.row_bytes);
    }
    for (int i = tid; i < k8; i += THREADS) {
        float wf[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r) f16x8_to_f32<IsBf16>(__ldg(&wrow[r][i]), wf[r]);
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const float4* x4 = reinterpret_cast<const float4*>(a.xf + static_cast<int64_t>(b) * a.k);
            const float4 xa = __ldg(&x4[2 * i]);
            const float4 xb = __ldg(&x4[2 * i + 1]);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[r][b] = fmaf(wf[r][e], xv[e], acc[r][b]);
        }
    }
    __shared__ float wsum[R][NB][THREADS / 32];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        reduce_lanes<32, NB>(acc[r]);
        if ((tid & 31) == 0) {
#pragma unroll
            for (int b = 0; b < NB; ++b) wsum[r][b][tid >> 5] = acc[r][b];
        }
    }
    __syncthreads();
    if (tid < R * NB) {
        const int r = tid / NB, b = tid % NB, row = row0 + r;
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < THREADS / 32; ++w) tot += wsum[r][b][w];
        if (row < a.out_rows) a.y[b * a.out_rows + row] = tot;
    }
}

constexpr int kF16Rows = 4;

template <bool IsBf16, int NB>
inline void dispatch_f16_v8_rows(const MatvecArgs& a, cudaStream_t st) {
    const int blocks = (a.out_rows + kF16Rows - 1) / kF16Rows;
    if (a.k <= 512) {
        k_matvec_f16_v8_rows<IsBf16, 128, NB, kF16Rows><<<blocks, 128, 0, st>>>(a);
    } else {
        k_matvec_f16_v8_rows<IsBf16, 256, NB, kF16Rows><<<blocks, 256, 0, st>>>(a);
    }
}

}  // namespace tona::cuda::kern
