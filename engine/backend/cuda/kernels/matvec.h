// Deterministic CUDA dense and GPU-indexed expert matvec kernels (NB = 1..8) for all 14 supported GGUF types.
// Dense kernels keep fixed per-lane sub-block stride and butterfly reduction for bit-identity across NB = 1..8.
// Indexed-expert kernels read expert IDs directly from GPU memory so CUDA Graphs never re-capture as routing changes.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "backend/cuda/kernels/dequant_q8.h"
#include "backend/cuda/kernels/dequant_q8_staged.h"
#include "backend/cuda/kernels/matvec_exp_fast.h"
#include "backend/cuda/kernels/matvec_wide.h"

namespace tona::cuda::kern {

template <uint32_t T, int L, int NB>
__global__ void k_matvec_q8(MatvecArgs a) {
    constexpr int kRowsPerWarp = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kRowsPerWarp + (lane / L);
    const uint64_t* grid = stage_iq2xxs_grid<T>();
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

// Indexed expert matvec: L = 8 lanes per row matches tona::cpu::experts_ffn_fix bit-for-bit across all K.
template <uint32_t T, int L>
__global__ void k_matvec_q8_exp(MatvecArgs a) {
    constexpr int kRowsPerWarp = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kRowsPerWarp + (lane / L);
    if (row >= a.out_rows) return;
    const int work_idx = blockIdx.y;
    const int exp_id = a.exp_ids[work_idx];
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const uint8_t* row_ptr = a.w + static_cast<int64_t>(exp_id) * a.exp_bytes + static_cast<int64_t>(row) * a.row_bytes;
    const int subs = a.k / 32;
    const int8_t* xb = a.xq + static_cast<int64_t>(x_idx) * a.k;
    const Q8Meta* mb = a.meta + static_cast<int64_t>(x_idx) * subs;
    float acc = 0.0f;
    for (int sub0 = j; sub0 < subs; sub0 += 2 * L) {
        Dec32 o0{};
        Dec32 o1{};
        decode_sub_q8<T>(row_ptr, sub0, o0);
        const bool has1 = (sub0 + L < subs);
        if (has1) decode_sub_q8<T>(row_ptr, sub0 + L, o1);
        int32_t xi0[8];
        load_x_sub(xb, sub0, xi0);
        acc = apply_sub_q8<T>(o0, xi0, mb[sub0], acc);
        if (has1) {
            int32_t xi1[8];
            load_x_sub(xb, sub0 + L, xi1);
            acc = apply_sub_q8<T>(o1, xi1, mb[sub0 + L], acc);
        }
    }
#pragma unroll
    for (int off = L / 2; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (j == 0) a.y[static_cast<int64_t>(work_idx) * a.out_rows + row] = acc;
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

template <int L, int NB>
__global__ void k_matvec_f32(MatvecArgs a) {
    constexpr int kRowsPerWarp = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kRowsPerWarp + (lane / L);
    if (row >= a.out_rows) return;
    const float* wrow = reinterpret_cast<const float*>(a.w + static_cast<int64_t>(row) * a.row_bytes);
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
    for (int i = j; i < a.k; i += L) {
        const float wv = wrow[i];
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] = fmaf(wv, a.xf[b * a.k + i], acc[b]);
    }
    reduce_lanes<L, NB>(acc);
    if (j == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) a.y[b * a.out_rows + row] = acc[b];
    }
}

template <int L>
__global__ void k_matvec_f32_exp(MatvecArgs a) {
    constexpr int kRowsPerWarp = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kRowsPerWarp + (lane / L);
    if (row >= a.out_rows) return;
    const int work_idx = blockIdx.y;
    const int exp_id = a.exp_ids[work_idx];
    const int x_idx = work_idx / a.x_div;
    const float* wrow = reinterpret_cast<const float*>(a.w + static_cast<int64_t>(exp_id) * a.exp_bytes +
                                                       static_cast<int64_t>(row) * a.row_bytes);
    const float* xb = a.xf + static_cast<int64_t>(x_idx) * a.k;
    float acc = 0.0f;
    for (int i = j; i < a.k; i += L) acc = fmaf(wrow[i], xb[i], acc);
#pragma unroll
    for (int off = L / 2; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (j == 0) a.y[static_cast<int64_t>(work_idx) * a.out_rows + row] = acc;
}

template <bool IsBf16, int L, int NB>
__global__ void k_matvec_f16(MatvecArgs a) {
    constexpr int kRowsPerWarp = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kRowsPerWarp + (lane / L);
    if (row >= a.out_rows) return;
    const uint16_t* wrow = reinterpret_cast<const uint16_t*>(a.w + static_cast<int64_t>(row) * a.row_bytes);
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
    for (int i = j; i < a.k; i += L) {
        const float wv = IsBf16 ? bf16_bits_to_f32(wrow[i]) : fp16_bits_to_f32(wrow[i]);
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] = fmaf(wv, a.xf[b * a.k + i], acc[b]);
    }
    reduce_lanes<L, NB>(acc);
    if (j == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) a.y[b * a.out_rows + row] = acc[b];
    }
}

template <bool IsBf16, int L>
__global__ void k_matvec_f16_exp(MatvecArgs a) {
    constexpr int kRowsPerWarp = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kRowsPerWarp + (lane / L);
    if (row >= a.out_rows) return;
    const int work_idx = blockIdx.y;
    const int exp_id = a.exp_ids[work_idx];
    const int x_idx = work_idx / a.x_div;
    const uint16_t* wrow = reinterpret_cast<const uint16_t*>(a.w + static_cast<int64_t>(exp_id) * a.exp_bytes +
                                                             static_cast<int64_t>(row) * a.row_bytes);
    const float* xb = a.xf + static_cast<int64_t>(x_idx) * a.k;
    float acc = 0.0f;
    for (int i = j; i < a.k; i += L) {
        const float wv = IsBf16 ? bf16_bits_to_f32(wrow[i]) : fp16_bits_to_f32(wrow[i]);
        acc = fmaf(wv, xb[i], acc);
    }
#pragma unroll
    for (int off = L / 2; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (j == 0) a.y[static_cast<int64_t>(work_idx) * a.out_rows + row] = acc;
}

template <uint32_t T, int NB>
inline void dispatch_q8_lanes(const MatvecArgs& a, cudaStream_t st) {
    const int threads = matvec_block_threads();
    if (a.k <= 512) {
        constexpr int L = 8;
        const int rows_blk = (threads / 32) * (32 / L);
        k_matvec_q8<T, L, NB><<<(a.out_rows + rows_blk - 1) / rows_blk, threads, 0, st>>>(a);
    } else {
        constexpr int L = 16;
        const int rows_blk = (threads / 32) * (32 / L);
        k_matvec_q8<T, L, NB><<<(a.out_rows + rows_blk - 1) / rows_blk, threads, 0, st>>>(a);
    }
}

template <uint32_t T>
constexpr bool is_sb256_exp_w32() {
    return T == 13 || T == 16 || T == 18 || T == 21 || T == 22 || T == 23;
}

constexpr int kExpRows = 4;  // rows per warp of the IQ2_XXS experts (test_cuda_matvec --bench)

template <uint32_t T>
inline void dispatch_q8_exp(const MatvecArgs& a, int nw, cudaStream_t st) {
    if constexpr (T == 12) {
        if (is_q4k_aligned(a)) {
            if (a.k >= 1024) {
                k_q4k_exp_w32_coal<<<dim3((a.out_rows + 3) / 4, nw), 128, 0, st>>>(a);
                return;
            }
            if (a.k >= 256) {
                k_q4k_exp_l8_coal<<<dim3((a.out_rows + 15) / 16, nw), 128, 0, st>>>(a);
                return;
            }
        }
    }
    if constexpr (T == 14) {
        if (is_q6k_aligned(a)) {
            k_q6k_exp_smem<<<dim3((a.out_rows + 3) / 4, nw), 128, 0, st>>>(a);
            return;
        }
    }
    if constexpr (is_sb256_exp_w32<T>()) {
        if ((a.k & 255) == 0 && a.k >= 1024) {
            if (T == 16 && wide_mv_enabled())
                k_matvec_q8_exp_w32_rows<T, kExpRows>
                    <<<dim3((a.out_rows + 4 * kExpRows - 1) / (4 * kExpRows), nw), 128, 0, st>>>(a);
            else
                k_matvec_q8_exp_w32<T><<<dim3((a.out_rows + 3) / 4, nw), 128, 0, st>>>(a);
            return;
        }
    }
    // Always L = 8 lanes/row for expert matvecs so GPU and CPU experts_ffn_fix sum in the exact same order.
    const int threads = matvec_block_threads();
    const int rows_blk = (threads / 32) * 4;
    dim3 grid((a.out_rows + rows_blk - 1) / rows_blk, nw);
    k_matvec_q8_exp<T, 8><<<grid, threads, 0, st>>>(a);
}

template <uint32_t T>
inline bool dispatch_q8_dense_fast(const MatvecArgs& a, cudaStream_t st) {
    if constexpr (T == 12) {
        if (a.k >= 512 && is_q4k_aligned(a)) {
            dispatch_q4k_dense(a, st);
            return true;
        }
    }
    if constexpr (T == 14) {
        if (is_q6k_aligned(a)) {
            dispatch_q6k_dense(a, st);
            return true;
        }
    }
    return false;
}

template <uint32_t T>
inline void dispatch_q8(const MatvecArgs& a, cudaStream_t st) {
    if (a.exp_ids) {
        const int nw = (a.n_work > 0) ? a.n_work : (a.nb * a.n_used);
        if (nw > 0) dispatch_q8_exp<T>(a, nw, st);
        return;
    }
    if (dispatch_q8_dense_fast<T>(a, st)) return;
    switch (a.nb) {
        case 1:
            dispatch_q8_lanes<T, 1>(a, st);
            return;
        case 2:
            dispatch_q8_lanes<T, 2>(a, st);
            return;
        case 3:
            dispatch_q8_lanes<T, 3>(a, st);
            return;
        case 4:
            dispatch_q8_lanes<T, 4>(a, st);
            return;
        case 5:
            dispatch_q8_lanes<T, 5>(a, st);
            return;
        case 6:
            dispatch_q8_lanes<T, 6>(a, st);
            return;
        case 7:
            dispatch_q8_lanes<T, 7>(a, st);
            return;
        default:
            dispatch_q8_lanes<T, 8>(a, st);
            return;
    }
}

template <int NB>
inline void dispatch_f32_nb(const MatvecArgs& a, cudaStream_t st) {
    const int threads = 256;
    if ((a.k & 3) == 0 && a.k >= 128) {
        constexpr int L = 32;
        const int rows_blk = threads / 32;
        k_matvec_f32_v4<L, NB><<<(a.out_rows + rows_blk - 1) / rows_blk, threads, 0, st>>>(a);
        return;
    }
    constexpr int L = 16;
    const int rows_blk = (threads / 32) * (32 / L);
    k_matvec_f32<L, NB><<<(a.out_rows + rows_blk - 1) / rows_blk, threads, 0, st>>>(a);
}

inline void dispatch_f32(const MatvecArgs& a, cudaStream_t st) {
    if (a.exp_ids) {
        const int threads = 256;
        const int rows_blk = (threads / 32) * 2;
        dim3 grid((a.out_rows + rows_blk - 1) / rows_blk, a.nb * a.n_used);
        k_matvec_f32_exp<16><<<grid, threads, 0, st>>>(a);
        return;
    }
    switch (a.nb) {
        case 1:
            dispatch_f32_nb<1>(a, st);
            return;
        case 2:
            dispatch_f32_nb<2>(a, st);
            return;
        case 3:
            dispatch_f32_nb<3>(a, st);
            return;
        case 4:
            dispatch_f32_nb<4>(a, st);
            return;
        case 5:
            dispatch_f32_nb<5>(a, st);
            return;
        case 6:
            dispatch_f32_nb<6>(a, st);
            return;
        case 7:
            dispatch_f32_nb<7>(a, st);
            return;
        default:
            dispatch_f32_nb<8>(a, st);
            return;
    }
}

template <bool IsBf16>
inline void dispatch_f16(const MatvecArgs& a, cudaStream_t st) {
    if (is_f16_v8_aligned(a)) {
        dispatch_f16_v8<IsBf16>(a, st);
        return;
    }
    const int threads = 256;
    const int rows_blk = (threads / 32) * 2;
    if (a.exp_ids) {
        dim3 grid((a.out_rows + rows_blk - 1) / rows_blk, a.nb * a.n_used);
        k_matvec_f16_exp<IsBf16, 16><<<grid, threads, 0, st>>>(a);
        return;
    }
    const int blocks = (a.out_rows + rows_blk - 1) / rows_blk;
    switch (a.nb) {
        case 1:
            k_matvec_f16<IsBf16, 16, 1><<<blocks, threads, 0, st>>>(a);
            return;
        case 2:
            k_matvec_f16<IsBf16, 16, 2><<<blocks, threads, 0, st>>>(a);
            return;
        case 3:
            k_matvec_f16<IsBf16, 16, 3><<<blocks, threads, 0, st>>>(a);
            return;
        case 4:
            k_matvec_f16<IsBf16, 16, 4><<<blocks, threads, 0, st>>>(a);
            return;
        case 5:
            k_matvec_f16<IsBf16, 16, 5><<<blocks, threads, 0, st>>>(a);
            return;
        case 6:
            k_matvec_f16<IsBf16, 16, 6><<<blocks, threads, 0, st>>>(a);
            return;
        case 7:
            k_matvec_f16<IsBf16, 16, 7><<<blocks, threads, 0, st>>>(a);
            return;
        default:
            k_matvec_f16<IsBf16, 16, 8><<<blocks, threads, 0, st>>>(a);
            return;
    }
}

inline bool launch_matvec_std(uint32_t type, const MatvecArgs& a, cudaStream_t st) {
    switch (type) {
        case 0:
            dispatch_f32(a, st);
            return true;
        case 1:
            dispatch_f16<false>(a, st);
            return true;
        case 30:
            dispatch_f16<true>(a, st);
            return true;
        case 8:
            dispatch_q8<8>(a, st);
            return true;
        case 12:
            dispatch_q8<12>(a, st);
            return true;
        case 13:
            dispatch_q8<13>(a, st);
            return true;
        case 14:
            dispatch_q8<14>(a, st);
            return true;
        default:
            return false;
    }
}

inline bool launch_matvec_iq(uint32_t type, const MatvecArgs& a, cudaStream_t st) {
    switch (type) {
        case 16:
            dispatch_q8<16>(a, st);
            return true;
        case 18:
            dispatch_q8<18>(a, st);
            return true;
        case 20:
            dispatch_q8<20>(a, st);
            return true;
        case 21:
            dispatch_q8<21>(a, st);
            return true;
        case 22:
            dispatch_q8<22>(a, st);
            return true;
        case 23:
            dispatch_q8<23>(a, st);
            return true;
        case 40:
            dispatch_q8<40>(a, st);
            return true;
        case 42:
            dispatch_q8<42>(a, st);
            return true;
        default:
            return false;
    }
}

inline void launch_matvec(uint32_t type, const MatvecArgs& a, cudaStream_t st) {
    if (launch_matvec_wide(type, a, st) || launch_matvec_std(type, a, st) || launch_matvec_iq(type, a, st)) return;
    throw std::runtime_error("CUDA matvec: unsupported ggml type " + std::to_string(type));
}

}  // namespace tona::cuda::kern
