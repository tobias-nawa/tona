// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// k_matvec_q8 with R rows per lane group: the activation loads of a sub serve R rows. At NB = 8 the one-row kernel
// loads 8 x 40 bytes of activations per 18 bytes of NVFP4 weights and is bound by L1
// (research/measurements/2026-11-29-cuda-drafter-kernels-3090ti.md). Bit-identical to k_matvec_q8<T, L, NB>: every
// row keeps its lane-to-sub map, its fmaf chain and the butterfly of reduce_lanes<L>.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/dequant_q8_staged.h"
#include "backends/cuda/kernels/matvec/matvec_dense_fast.h"

namespace tona::cuda::kern {

template <uint32_t T, int L, int NB, int R>
__global__ void k_matvec_q8_rows(MatvecArgs a) {
    constexpr int kGroups = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row0 = ((blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kGroups + (lane / L)) * R;
    const void* grid = stage_iq_grid<T>();
    if (row0 >= a.out_rows) return;
    const uint8_t* rp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) rp[r] = a.w + static_cast<int64_t>(min(row0 + r, a.out_rows - 1)) * a.row_bytes;
    const int subs = a.k / 32;
    float acc[R][NB];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[r][b] = 0.0f;
    for (int sub = j; sub < subs; sub += L) {
        Dec32 o[R];
#pragma unroll
        for (int r = 0; r < R; ++r) decode_sub_g<T>(rp[r], sub, o[r], grid);
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            int32_t xi[8];
            load_x_sub(a.xq + b * a.k, sub, xi);
            const Q8Meta m = a.meta[b * subs + sub];
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r][b] = apply_sub_q8<T>(o[r], xi, m, acc[r][b]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) reduce_lanes<L, NB>(acc[r]);
    if (j == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= a.out_rows) break;
#pragma unroll
            for (int b = 0; b < NB; ++b) a.y[b * a.out_rows + row0 + r] = acc[r][b];
        }
    }
}

template <uint32_t T, int NB, int R>
inline void dispatch_q8_rows(const MatvecArgs& a, cudaStream_t st) {
    const int threads = 128;
    if (a.k <= 512) {
        constexpr int L = 8;
        const int rows_blk = (threads / 32) * (32 / L) * R;
        k_matvec_q8_rows<T, L, NB, R><<<(a.out_rows + rows_blk - 1) / rows_blk, threads, 0, st>>>(a);
    } else {
        constexpr int L = 16;
        const int rows_blk = (threads / 32) * (32 / L) * R;
        k_matvec_q8_rows<T, L, NB, R><<<(a.out_rows + rows_blk - 1) / rows_blk, threads, 0, st>>>(a);
    }
}

}  // namespace tona::cuda::kern
