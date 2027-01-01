// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Dense matvec kernels as a per-warp device body plus a thin __global__ wrapper. The body takes the warp index over the
// whole grid, so a fused kernel with another block shape (nh_router_fused.h) runs the same arithmetic per row.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/dequant_q8_staged.h"
#include "backends/cuda/kernels/matvec/matvec_dense_fast.h"

namespace tona::cuda::kern {

// One warp's rows of the dense Q8-family matvec; gwarp is the warp index over the whole grid (see matvec_f32_v4_warp).
template <uint32_t T, int L, int NB>
__device__ __forceinline__ void matvec_q8_warp(const MatvecArgs& a, int gwarp, int lane) {
    constexpr int kRowsPerWarp = 32 / L;
    const int j = lane & (L - 1);
    const int row = gwarp * kRowsPerWarp + (lane / L);
    const void* grid = nullptr;
    if constexpr (NB > 1)
        grid = stage_iq_grid<T>();
    else
        grid = stage_iq2xxs_grid<T>();
    if (row >= a.out_rows) return;
    const uint8_t* row_ptr = a.w + static_cast<int64_t>(row) * a.row_bytes;
    const int subs = a.k / 32;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

    if constexpr (NB <= 4) {
        for (int sub0 = j; sub0 < subs; sub0 += 2 * L) {
            Dec32 o0{};
            Dec32 o1{};
            decode_sub_g<T>(row_ptr, sub0, o0, grid);
            const bool has1 = (sub0 + L < subs);
            if (has1) decode_sub_g<T>(row_ptr, sub0 + L, o1, grid);
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                int32_t xi0[8];
                load_x_sub(a.xq + b * a.k, sub0, xi0);
                acc[b] = apply_sub_q8<T>(o0, xi0, a.meta[b * subs + sub0], acc[b]);
                if (has1) {
                    int32_t xi1[8];
                    load_x_sub(a.xq + b * a.k, sub0 + L, xi1);
                    acc[b] = apply_sub_q8<T>(o1, xi1, a.meta[b * subs + sub0 + L], acc[b]);
                }
            }
        }
    } else {
        for (int sub0 = j; sub0 < subs; sub0 += L) {
            Dec32 o0{};
            decode_sub_g<T>(row_ptr, sub0, o0, grid);
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                int32_t xi0[8];
                load_x_sub(a.xq + b * a.k, sub0, xi0);
                acc[b] = apply_sub_q8<T>(o0, xi0, a.meta[b * subs + sub0], acc[b]);
            }
        }
    }
    reduce_lanes<L, NB>(acc);
    if (j == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) a.y[b * a.out_rows + row] = acc[b];
    }
}

template <uint32_t T, int L, int NB>
__global__ void k_matvec_q8(MatvecArgs a) {
    matvec_q8_warp<T, L, NB>(a, blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32), threadIdx.x & 31);
}

// One warp's rows of the F32 matvec. gwarp is the warp index over the whole grid: the arithmetic of a row does not
// depend on the block shape, so a persistent kernel with its own block layout calls the same body.
template <int L, int NB>
__device__ __forceinline__ void matvec_f32_v4_warp(const MatvecArgs& a, int gwarp, int lane) {
    constexpr int kRowsPerWarp = 32 / L;
    const int j = lane & (L - 1);
    const int row = gwarp * kRowsPerWarp + (lane / L);
    if (row >= a.out_rows) return;
    const float4* wrow = reinterpret_cast<const float4*>(a.w + static_cast<int64_t>(row) * a.row_bytes);
    const int k4 = a.k / 4;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
    for (int i = j; i < k4; i += L) {
        const float4 wv = wrow[i];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const float4 xv = reinterpret_cast<const float4*>(a.xf + b * a.k)[i];
            acc[b] = fmaf(wv.x, xv.x, acc[b]);
            acc[b] = fmaf(wv.y, xv.y, acc[b]);
            acc[b] = fmaf(wv.z, xv.z, acc[b]);
            acc[b] = fmaf(wv.w, xv.w, acc[b]);
        }
    }
    reduce_lanes<L, NB>(acc);
    if (j == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) a.y[b * a.out_rows + row] = acc[b];
    }
}

template <int L, int NB>
__global__ void k_matvec_f32_v4(MatvecArgs a) {
    matvec_f32_v4_warp<L, NB>(a, blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32), threadIdx.x & 31);
}

}  // namespace tona::cuda::kern
