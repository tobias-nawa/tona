// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deterministic CUDA dense and batched-expert matvec kernels (B = 1, 2, 4, 8) for all 12 Tona quant formats.
// Fixed per-lane sub-block stride and fixed butterfly reduction ensure bit-identity between B = 1 and B = 2, 4, 8.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "m0_dequant_q8.h"

namespace tona::cuda_m0 {

struct MatvecArgs {
    const uint8_t* w;
    const int8_t* xq;
    const Q8Meta* meta;
    const float* xf;
    float* y;
    int64_t row_bytes;
    int64_t exp_bytes;
    int k;
    int out_rows;
    int n_exp;
    int nb;
};

template <int L, int NB>
__device__ __forceinline__ void reduce_row_lanes(float (&acc)[NB]) {
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#pragma unroll
        for (int off = L / 2; off > 0; off >>= 1) {
            acc[b] += __shfl_xor_sync(0xFFFFFFFFu, acc[b], off);
        }
    }
}

template <uint32_t T, int L, int NB>
__global__ void k_matvec_q8(MatvecArgs a) {
    constexpr int kRowsPerWarp = 32 / L;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int row_in_warp = lane / L;
    const int j = lane & (L - 1);
    const int global_row = (blockIdx.x * (blockDim.x / 32) + warp) * kRowsPerWarp + row_in_warp;
    if (global_row >= a.out_rows) return;
    const int exp_id = blockIdx.y;
    const uint8_t* row_ptr = a.w + exp_id * a.exp_bytes + static_cast<int64_t>(global_row) * a.row_bytes;
    const int subs = a.k / 32;

    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

    // Use 2 sub-blocks in flight for NB <= 4 to hide GDDR7 latency; 1 sub-block at NB == 8 to halve register pressure.
    // Both execute apply_sub_q8 in the exact same sequential order, preserving bit-identity across B = 1, 2, 4, 8.
    if constexpr (NB <= 4) {
        for (int sub0 = j; sub0 < subs; sub0 += 2 * L) {
            Dec32 o0{};
            Dec32 o1{};
            decode_sub_q8<T>(row_ptr, sub0, o0);
            const bool has1 = (sub0 + L < subs);
            if (has1) decode_sub_q8<T>(row_ptr, sub0 + L, o1);
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const int8_t* xb = a.xq + (exp_id * NB + b) * a.k;
                const Q8Meta* mb = a.meta + (exp_id * NB + b) * subs;
                const uint4* xp0 = reinterpret_cast<const uint4*>(xb + sub0 * 32);
                const uint4 v0 = xp0[0];
                const uint4 v1 = xp0[1];
                const int32_t xi0[8] = {(int32_t)v0.x, (int32_t)v0.y, (int32_t)v0.z, (int32_t)v0.w,
                                        (int32_t)v1.x, (int32_t)v1.y, (int32_t)v1.z, (int32_t)v1.w};
                acc[b] = apply_sub_q8<T>(o0, xi0, mb[sub0], acc[b]);
                if (has1) {
                    const uint4* xp1 = reinterpret_cast<const uint4*>(xb + (sub0 + L) * 32);
                    const uint4 u0 = xp1[0];
                    const uint4 u1 = xp1[1];
                    const int32_t xi1[8] = {(int32_t)u0.x, (int32_t)u0.y, (int32_t)u0.z, (int32_t)u0.w,
                                            (int32_t)u1.x, (int32_t)u1.y, (int32_t)u1.z, (int32_t)u1.w};
                    acc[b] = apply_sub_q8<T>(o1, xi1, mb[sub0 + L], acc[b]);
                }
            }
        }
    } else {
        for (int sub0 = j; sub0 < subs; sub0 += L) {
            Dec32 o0{};
            decode_sub_q8<T>(row_ptr, sub0, o0);
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const int8_t* xb = a.xq + (exp_id * NB + b) * a.k;
                const Q8Meta* mb = a.meta + (exp_id * NB + b) * subs;
                const uint4* xp0 = reinterpret_cast<const uint4*>(xb + sub0 * 32);
                const uint4 v0 = xp0[0];
                const uint4 v1 = xp0[1];
                const int32_t xi0[8] = {(int32_t)v0.x, (int32_t)v0.y, (int32_t)v0.z, (int32_t)v0.w,
                                        (int32_t)v1.x, (int32_t)v1.y, (int32_t)v1.z, (int32_t)v1.w};
                acc[b] = apply_sub_q8<T>(o0, xi0, mb[sub0], acc[b]);
            }
        }
    }
    reduce_row_lanes<L, NB>(acc);
    if (j == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            a.y[(exp_id * NB + b) * a.out_rows + global_row] = acc[b];
        }
    }
}

template <bool IsBf16, int L, int NB>
__global__ void k_matvec_f16bf16(MatvecArgs a) {
    constexpr int kRowsPerWarp = 32 / L;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int row_in_warp = lane / L;
    const int j = lane & (L - 1);
    const int global_row = (blockIdx.x * (blockDim.x / 32) + warp) * kRowsPerWarp + row_in_warp;
    if (global_row >= a.out_rows) return;
    const int exp_id = blockIdx.y;
    const uint4* wrow =
        reinterpret_cast<const uint4*>(a.w + exp_id * a.exp_bytes + static_cast<int64_t>(global_row) * a.row_bytes);
    const int nvec = a.k / 8;  // 8 f16/bf16 weights per uint4 load

    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

    for (int v = j; v < nvec; v += L) {
        const uint4 raw = wrow[v];
        const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
        float wf[8];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if constexpr (IsBf16) {
                const __nv_bfloat162 bf = *reinterpret_cast<const __nv_bfloat162*>(&u[p]);
                const float2 f2 = __bfloat1622float2(bf);
                wf[2 * p] = f2.x;
                wf[2 * p + 1] = f2.y;
            } else {
                const __half2 h2 = *reinterpret_cast<const __half2*>(&u[p]);
                const float2 f2 = __half22float2(h2);
                wf[2 * p] = f2.x;
                wf[2 * p + 1] = f2.y;
            }
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const float4* xp = reinterpret_cast<const float4*>(a.xf + (exp_id * NB + b) * a.k + v * 8);
            const float4 x0 = xp[0];
            const float4 x1 = xp[1];
            acc[b] = fmaf(wf[0], x0.x, acc[b]);
            acc[b] = fmaf(wf[1], x0.y, acc[b]);
            acc[b] = fmaf(wf[2], x0.z, acc[b]);
            acc[b] = fmaf(wf[3], x0.w, acc[b]);
            acc[b] = fmaf(wf[4], x1.x, acc[b]);
            acc[b] = fmaf(wf[5], x1.y, acc[b]);
            acc[b] = fmaf(wf[6], x1.z, acc[b]);
            acc[b] = fmaf(wf[7], x1.w, acc[b]);
        }
    }
    reduce_row_lanes<L, NB>(acc);
    if (j == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            a.y[(exp_id * NB + b) * a.out_rows + global_row] = acc[b];
        }
    }
}

template <uint32_t T, int NB>
inline void dispatch_q8_lanes(const MatvecArgs& a) {
    const int threads = 256;
    if (a.k <= 512) {
        constexpr int L = 8;
        const int rows_blk = (threads / 32) * (32 / L);
        dim3 grid((a.out_rows + rows_blk - 1) / rows_blk, a.n_exp);
        k_matvec_q8<T, L, NB><<<grid, threads>>>(a);
    } else {
        constexpr int L = 16;
        const int rows_blk = (threads / 32) * (32 / L);
        dim3 grid((a.out_rows + rows_blk - 1) / rows_blk, a.n_exp);
        k_matvec_q8<T, L, NB><<<grid, threads>>>(a);
    }
}

template <uint32_t T>
inline void dispatch_q8_nb(const MatvecArgs& a) {
    if (a.nb == 1) {
        dispatch_q8_lanes<T, 1>(a);
    } else if (a.nb == 2) {
        dispatch_q8_lanes<T, 2>(a);
    } else if (a.nb == 4) {
        dispatch_q8_lanes<T, 4>(a);
    } else {
        dispatch_q8_lanes<T, 8>(a);
    }
}

template <bool IsBf16>
inline void dispatch_f16_nb(const MatvecArgs& a) {
    const int threads = 256;
    constexpr int L = 16;
    const int rows_blk = (threads / 32) * (32 / L);
    dim3 grid((a.out_rows + rows_blk - 1) / rows_blk, a.n_exp);
    if (a.nb == 1) {
        k_matvec_f16bf16<IsBf16, L, 1><<<grid, threads>>>(a);
    } else if (a.nb == 2) {
        k_matvec_f16bf16<IsBf16, L, 2><<<grid, threads>>>(a);
    } else if (a.nb == 4) {
        k_matvec_f16bf16<IsBf16, L, 4><<<grid, threads>>>(a);
    } else {
        k_matvec_f16bf16<IsBf16, L, 8><<<grid, threads>>>(a);
    }
}

inline void launch_matvec(uint32_t type, const MatvecArgs& a) {
    switch (type) {
        case 1:
            dispatch_f16_nb<false>(a);
            break;
        case 30:
            dispatch_f16_nb<true>(a);
            break;
        case 8:
            dispatch_q8_nb<8>(a);
            break;
        case 42:
            dispatch_q8_nb<42>(a);
            break;
        case 12:
            dispatch_q8_nb<12>(a);
            break;
        case 14:
            dispatch_q8_nb<14>(a);
            break;
        case 20:
            dispatch_q8_nb<20>(a);
            break;
        case 23:
            dispatch_q8_nb<23>(a);
            break;
        case 16:
            dispatch_q8_nb<16>(a);
            break;
        case 22:
            dispatch_q8_nb<22>(a);
            break;
        case 18:
            dispatch_q8_nb<18>(a);
            break;
        case 21:
            dispatch_q8_nb<21>(a);
            break;
        default:
            fprintf(stderr, "unsupported matvec type %u\n", type);
            exit(3);
    }
}

}  // namespace tona::cuda_m0
