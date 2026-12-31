// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Bit-exact warp-staged SMEM dense matvec kernel for odd-super-block Q6_K (type 14, e.g. k = 2304).
// Matches k_matvec_q8<14, 16, NB> bit-for-bit across NB = 1..8 (zero LDG.U16).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/matvec/matvec_dense_fast.h"

namespace tona::cuda::kern {

// Stages 1 or 2 Q6_K super-blocks (210 or 420 B) from a 2-byte aligned pointer into SMEM via coalesced uint32 loads.
__device__ __forceinline__ uint32_t q6k_stage_l16(const uint8_t* row_ptr, int sb0, bool two, int j, uint32_t* sw) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr + static_cast<int64_t>(sb0) * 210);
    const uint32_t mis = static_cast<uint32_t>(addr & 2u);
    const uint32_t* src = reinterpret_cast<const uint32_t*>(addr - mis);
    if (two) {
        const int n32 = mis ? 106 : 105;
#pragma unroll
        for (int c = 0; c < 6; ++c) sw[c * 16 + j] = __ldg(&src[c * 16 + j]);
        if (96 + j < n32) sw[96 + j] = __ldg(&src[96 + j]);
    } else {
#pragma unroll
        for (int c = 0; c < 3; ++c) sw[c * 16 + j] = __ldg(&src[c * 16 + j]);
        if (j < (mis ? 5 : 4)) sw[48 + j] = __ldg(&src[48 + j]);
        if (!mis && j == 0) reinterpret_cast<uint16_t*>(sw)[104] = __ldg(reinterpret_cast<const uint16_t*>(addr + 208));
    }
    return mis;
}

// Q6_K (210 B/super-block, handles odd super-block counts like k = 2304): 16 lanes/row, 2 warps (4 rows)/block
// load 420 B (or 210 B) via coalesced uint32 loads into SMEM (zero OOB reads). Bit-exact to k_matvec_q8<14, 16, NB>.
template <int NB>
__global__ void k_q6k_dense_l16_smem(MatvecArgs a) {
    __shared__ uint32_t s_buf[4][108];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int grp = (warp << 1) | (lane >> 4), j = lane & 15;
    if ((blockIdx.x * 2 + warp) * 2 >= a.out_rows) return;
    const int row = blockIdx.x * 4 + grp;
    const uint8_t* rp = a.w + static_cast<int64_t>(min(row, a.out_rows - 1)) * a.row_bytes;
    const int subs = a.k >> 5, n_sb = a.k >> 8;
    uint32_t* sw = s_buf[grp];
    float acc[NB] = {};
    for (int sb0 = 0; sb0 < n_sb; sb0 += 2) {
        const bool two = (sb0 + 1 < n_sb), active = two || (j < 8);
        const uint32_t mis = q6k_stage_l16(rp, sb0, two, j, sw);
        __syncwarp();
        if (active) {
            Dec32 o{};
            decode_sub_q8<14>(reinterpret_cast<const uint8_t*>(sw) + mis, j, o);
            const int sub = sb0 * 8 + j;
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                int32_t xi[8];
                load_x_sub(a.xq + static_cast<int64_t>(b) * a.k, sub, xi);
                acc[b] = apply_sub_q8<14>(o, xi, a.meta[static_cast<int64_t>(b) * subs + sub], acc[b]);
            }
        }
        __syncwarp();
    }
    reduce_lanes<16, NB>(acc);
    if (j == 0 && row < a.out_rows) {
#pragma unroll
        for (int b = 0; b < NB; ++b) a.y[static_cast<int64_t>(b) * a.out_rows + row] = acc[b];
    }
}

inline bool is_q6k_l16_smem_aligned(const MatvecArgs& a) {
    return !a.exp_ids && a.k > 512 && (a.k & 255) == 0 && (a.k & 511) != 0 &&
           (reinterpret_cast<uintptr_t>(a.w) & 1u) == 0 && (a.row_bytes & 1) == 0;
}

inline void dispatch_q6k_dense_l16_smem(const MatvecArgs& a, cudaStream_t st) {
    const int blocks = (a.out_rows + 3) / 4;
    switch (a.nb) {
        case 1:
            k_q6k_dense_l16_smem<1><<<blocks, 64, 0, st>>>(a);
            return;
        case 2:
            k_q6k_dense_l16_smem<2><<<blocks, 64, 0, st>>>(a);
            return;
        case 3:
            k_q6k_dense_l16_smem<3><<<blocks, 64, 0, st>>>(a);
            return;
        case 4:
            k_q6k_dense_l16_smem<4><<<blocks, 64, 0, st>>>(a);
            return;
        case 5:
            k_q6k_dense_l16_smem<5><<<blocks, 64, 0, st>>>(a);
            return;
        case 6:
            k_q6k_dense_l16_smem<6><<<blocks, 64, 0, st>>>(a);
            return;
        case 7:
            k_q6k_dense_l16_smem<7><<<blocks, 64, 0, st>>>(a);
            return;
        default:
            k_q6k_dense_l16_smem<8><<<blocks, 64, 0, st>>>(a);
            return;
    }
}

}  // namespace tona::cuda::kern
