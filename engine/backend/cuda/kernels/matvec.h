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

namespace tona::cuda::kern {

struct MatvecArgs {
    const uint8_t* w;
    const int8_t* xq;
    const Q8Meta* meta;
    const float* xf;
    float* y;
    const int* exp_ids;     // nullptr for dense; [n_work] device slot/expert IDs
    const int* work_x_idx;  // optional [n_work] input vector index; nullptr uses work_idx / x_div
    int64_t row_bytes;
    int64_t exp_bytes;
    int k;
    int out_rows;
    int n_used;  // 1 for dense; n_expert_used for resident experts
    int nb;
    int x_div;   // input vector index = blockIdx.y / x_div when work_x_idx == nullptr
    int n_work;  // > 0 overrides nb * n_used grid.y for sparse offload hit worklists
};

template <int L, int NB>
__device__ __forceinline__ void reduce_lanes(float (&acc)[NB]) {
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#pragma unroll
        for (int off = L / 2; off > 0; off >>= 1) acc[b] += __shfl_xor_sync(0xFFFFFFFFu, acc[b], off);
    }
}

__device__ __forceinline__ void load_x_sub(const int8_t* xb, int sub, int32_t (&xi)[8]) {
    const uint4* xp = reinterpret_cast<const uint4*>(xb + sub * 32);
    const uint4 v0 = xp[0];
    const uint4 v1 = xp[1];
    xi[0] = static_cast<int32_t>(v0.x);
    xi[1] = static_cast<int32_t>(v0.y);
    xi[2] = static_cast<int32_t>(v0.z);
    xi[3] = static_cast<int32_t>(v0.w);
    xi[4] = static_cast<int32_t>(v1.x);
    xi[5] = static_cast<int32_t>(v1.y);
    xi[6] = static_cast<int32_t>(v1.z);
    xi[7] = static_cast<int32_t>(v1.w);
}

template <uint32_t T, int L, int NB>
__global__ void k_matvec_q8(MatvecArgs a) {
    constexpr int kRowsPerWarp = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kRowsPerWarp + (lane / L);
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
            decode_sub_q8<T>(row_ptr, sub0, o0);
            const bool has1 = (sub0 + L < subs);
            if (has1) decode_sub_q8<T>(row_ptr, sub0 + L, o1);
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
            decode_sub_q8<T>(row_ptr, sub0, o0);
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

template <int L, int NB>
__global__ void k_matvec_f32_v4(MatvecArgs a) {
    constexpr int kRowsPerWarp = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kRowsPerWarp + (lane / L);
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
    // 128 threads/block doubles grid block count vs 256 on 128-SM GPUs without changing per-row reduction order.
    const int threads = 128;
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
inline void dispatch_q8(const MatvecArgs& a, cudaStream_t st) {
    if (a.exp_ids) {
        const int nw = (a.n_work > 0) ? a.n_work : (a.nb * a.n_used);
        if (nw <= 0) return;
        const int threads = 128;
        // Always L = 8 lanes/row for expert matvecs so GPU and CPU experts_ffn_fix sum in the exact same order.
        // 128 threads/block (16 rows/block) doubles block count vs 256 to eliminate tail-wave quantization on 36 SMs.
        const int rows_blk = (threads / 32) * 4;
        dim3 grid((a.out_rows + rows_blk - 1) / rows_blk, nw);
        k_matvec_q8_exp<T, 8><<<grid, threads, 0, st>>>(a);
        return;
    }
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
        case 42:
            dispatch_q8<42>(a, st);
            return true;
        default:
            return false;
    }
}

inline void launch_matvec(uint32_t type, const MatvecArgs& a, cudaStream_t st) {
    if (launch_matvec_std(type, a, st) || launch_matvec_iq(type, a, st)) return;
    throw std::runtime_error("CUDA matvec: unsupported ggml type " + std::to_string(type));
}

}  // namespace tona::cuda::kern
