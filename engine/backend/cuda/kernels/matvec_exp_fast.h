// Bit-exact warp-coalesced CUDA expert decode matvec kernels (exact L = 8 sequential sub-block fmaf order).
// Matches tona::cpu::experts_ffn_fix bit-for-bit across all K for placement-invariant resident/offloaded decode.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backend/cuda/kernels/dequant_q8_staged.h"
#include "backend/cuda/kernels/matvec_dense_fast.h"

namespace tona::cuda::kern {

struct Q4kSbCtx {
    const uint8_t* row_ptr;
    const int8_t* xb;
    const Q8Meta* mb;
};

// Bit-exact coalesced Q4_K super-block helper: 8 lanes load 128 B contiguous uint4 and swap int32 halves via XOR 1.
__device__ __forceinline__ float2 q4k_sb_r_exact(const Q4kSbCtx& ctx, int sb, bool active, int j) {
    const int jj = j >> 1;
    const int hi16 = j & 1;
    int32_t de = 0;
    int32_t do_ = 0;
    const uint8_t* bp = nullptr;
    if (active) {
        bp = ctx.row_ptr + sb * 144;
        const uint4 qv = *reinterpret_cast<const uint4*>(bp + 16 + j * 16);
        const int sub_even = sb * 8 + 2 * jj;
        const uint4 xe = *reinterpret_cast<const uint4*>(ctx.xb + sub_even * 32 + hi16 * 16);
        const uint4 xo = *reinterpret_cast<const uint4*>(ctx.xb + (sub_even + 1) * 32 + hi16 * 16);
        de = dp4a_u8s8(static_cast<int32_t>(qv.x & 0x0F0F0F0Fu), static_cast<int32_t>(xe.x), 0);
        de = dp4a_u8s8(static_cast<int32_t>(qv.y & 0x0F0F0F0Fu), static_cast<int32_t>(xe.y), de);
        de = dp4a_u8s8(static_cast<int32_t>(qv.z & 0x0F0F0F0Fu), static_cast<int32_t>(xe.z), de);
        de = dp4a_u8s8(static_cast<int32_t>(qv.w & 0x0F0F0F0Fu), static_cast<int32_t>(xe.w), de);
        do_ = dp4a_u8s8(static_cast<int32_t>((qv.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xo.x), 0);
        do_ = dp4a_u8s8(static_cast<int32_t>((qv.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xo.y), do_);
        do_ = dp4a_u8s8(static_cast<int32_t>((qv.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xo.z), do_);
        do_ = dp4a_u8s8(static_cast<int32_t>((qv.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xo.w), do_);
    }
    const int32_t recv_val = __shfl_xor_sync(0xFFFFFFFFu, hi16 ? de : do_, 1);
    if (!active) return make_float2(0.0f, 0.0f);
    const int32_t lo = hi16 ? recv_val : de;
    const int32_t hi = hi16 ? do_ : recv_val;
    int sc = 0, mn = 0;
    scale_min_k4(j, bp + 4, sc, mn);
    const float s = __fmul_rn(fp16_bits_to_f32(ld_u16(bp)), static_cast<float>(sc));
    const float bias = __fmul_rn(-fp16_bits_to_f32(ld_u16(bp + 2)), static_cast<float>(mn));
    const Q8Meta m = ctx.mb[sb * 8 + j];
    float r = fmaf(s, static_cast<float>(hi), __fmul_rn(s, static_cast<float>(lo)));
    return make_float2(fmaf(bias, static_cast<float>(m.s1), fmaf(bias, static_cast<float>(m.s0), r)), m.d);
}

// Bit-exact coalesced Q4_K expert (L = 8, 4 rows/warp): best for short K = 512.
static __global__ void k_q4k_exp_l8_coal(MatvecArgs a) {
    const int lane = threadIdx.x & 31;
    const int j = lane & 7;
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * 4 + (lane >> 3);
    const bool valid_row = (row < a.out_rows);
    const int work_idx = blockIdx.y;
    const int exp_id = a.exp_ids[work_idx];
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const Q4kSbCtx ctx{
        a.w + static_cast<int64_t>(exp_id) * a.exp_bytes + static_cast<int64_t>(row) * a.row_bytes,
        a.xq + static_cast<int64_t>(x_idx) * a.k,
        a.meta + static_cast<int64_t>(x_idx) * (a.k >> 5),
    };
    const int n_sb = a.k >> 8;
    float acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const float2 rm = q4k_sb_r_exact(ctx, sb, valid_row, j);
        if (valid_row) acc = fmaf(rm.y, rm.x, acc);
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (valid_row && j == 0) a.y[static_cast<int64_t>(work_idx) * a.out_rows + row] = acc;
}

// Bit-exact 1-warp-per-row coalesced Q4_K expert (4 super-blocks/iter, exact L = 8 sequential fmaf order).
static __global__ void k_q4k_exp_w32_coal(MatvecArgs a) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int j = lane & 7;
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row >= a.out_rows) return;
    const int work_idx = blockIdx.y;
    const int exp_id = a.exp_ids[work_idx];
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const Q4kSbCtx ctx{
        a.w + static_cast<int64_t>(exp_id) * a.exp_bytes + static_cast<int64_t>(row) * a.row_bytes,
        a.xq + static_cast<int64_t>(x_idx) * a.k,
        a.meta + static_cast<int64_t>(x_idx) * (a.k >> 5),
    };
    const int n_sb = a.k >> 8;
    float acc = 0.0f;
    for (int sb0 = 0; sb0 < n_sb; sb0 += 4) {
        const float2 rm = q4k_sb_r_exact(ctx, sb0 + g, (sb0 + g) < n_sb, j);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float rk = __shfl_sync(0xFFFFFFFFu, rm.x, j + 8 * k);
            const float dk = __shfl_sync(0xFFFFFFFFu, rm.y, j + 8 * k);
            if (g == 0 && (sb0 + k) < n_sb) acc = fmaf(dk, rk, acc);
        }
    }
    if (g == 0) {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFu, acc, off);
        if (j == 0) a.y[static_cast<int64_t>(work_idx) * a.out_rows + row] = acc;
    }
}

// Bit-exact warp-staged SMEM Q6_K expert (zero LDG.U16, exact L = 8 sequential fmaf order).
static __global__ void k_q6k_exp_smem(MatvecArgs a) {
    __shared__ uint32_t s_buf[4][108];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int j = lane & 7;
    const int row = blockIdx.x * 4 + warp;
    if (row >= a.out_rows) return;
    const int work_idx = blockIdx.y;
    const int exp_id = a.exp_ids[work_idx];
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const uint8_t* row_ptr = a.w + static_cast<int64_t>(exp_id) * a.exp_bytes + static_cast<int64_t>(row) * a.row_bytes;
    const int n_sb = a.k >> 8;
    const int8_t* xb = a.xq + static_cast<int64_t>(x_idx) * a.k;
    const Q8Meta* mb = a.meta + static_cast<int64_t>(x_idx) * (a.k >> 5);
    uint32_t* sw = s_buf[warp];
    const uint8_t* sb_bytes = reinterpret_cast<const uint8_t*>(sw);
    float acc = 0.0f;
    for (int sb0 = 0; sb0 < n_sb; sb0 += 2) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(row_ptr + sb0 * 210);
        sw[lane] = __ldg(&src[lane]);
        sw[lane + 32] = __ldg(&src[lane + 32]);
        sw[lane + 64] = __ldg(&src[lane + 64]);
        if (lane < 9) sw[lane + 96] = __ldg(&src[lane + 96]);
        __syncwarp();
        float r = 0.0f, md = 0.0f;
        if (g < 2) {
            const int sub = (sb0 + g) * 8 + j;
            Dec32 o{};
            decode_sub_q8<14>(sb_bytes, g * 8 + j, o);
            int32_t xi[8];
            load_x_sub(xb, sub, xi);
            const Q8Meta m = mb[sub];
            md = m.d;
            r = sub_dot_r<14>(o, xi, m);
        }
        const float r0 = __shfl_sync(0xFFFFFFFFu, r, j);
        const float d0 = __shfl_sync(0xFFFFFFFFu, md, j);
        const float r1 = __shfl_sync(0xFFFFFFFFu, r, j + 8);
        const float d1 = __shfl_sync(0xFFFFFFFFu, md, j + 8);
        if (g == 0) {
            acc = fmaf(d0, r0, acc);
            acc = fmaf(d1, r1, acc);
        }
        __syncwarp();
    }
    if (g == 0) {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFu, acc, off);
        if (j == 0) a.y[static_cast<int64_t>(work_idx) * a.out_rows + row] = acc;
    }
}

// Bit-exact 1-warp-per-row expert matvec for 256-elem super-block formats (exact L = 8 sequential fmaf order).
template <uint32_t T>
__global__ void k_matvec_q8_exp_w32(MatvecArgs a) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int j = lane & 7;
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const uint64_t* grid = stage_iq2xxs_grid<T>();
    if (row >= a.out_rows) return;
    const int work_idx = blockIdx.y;
    const int exp_id = a.exp_ids[work_idx];
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const uint8_t* row_ptr = a.w + static_cast<int64_t>(exp_id) * a.exp_bytes + static_cast<int64_t>(row) * a.row_bytes;
    const int n_sb = a.k >> 8;
    const int8_t* xb = a.xq + static_cast<int64_t>(x_idx) * a.k;
    const Q8Meta* mb = a.meta + static_cast<int64_t>(x_idx) * (a.k >> 5);
    float acc = 0.0f;
    for (int sb0 = 0; sb0 < n_sb; sb0 += 4) {
        const int sb = sb0 + g;
        float r = 0.0f, md = 0.0f;
        if (sb < n_sb) {
            const int sub = sb * 8 + j;
            Dec32 o{};
            decode_sub_g<T>(row_ptr, sub, o, grid);
            int32_t xi[8];
            load_x_sub(xb, sub, xi);
            const Q8Meta m = mb[sub];
            md = m.d;
            r = sub_dot_r<T>(o, xi, m);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float rk = __shfl_sync(0xFFFFFFFFu, r, j + 8 * k);
            const float dk = __shfl_sync(0xFFFFFFFFu, md, j + 8 * k);
            if (g == 0 && (sb0 + k) < n_sb) acc = fmaf(dk, rk, acc);
        }
    }
    if (g == 0) {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFu, acc, off);
        if (j == 0) a.y[static_cast<int64_t>(work_idx) * a.out_rows + row] = acc;
    }
}

// k_matvec_q8_exp_w32<T> with R rows per warp: the row's per-lane math, shuffles and butterfly are the same, the R rows
// share the activation loads and keep R row reads in flight. One row per warp issues one 264-byte chain per warp and
// reaches 300 GB/s on the Bolt experts (research/measurements/2026-11-29-cuda-drafter-kernels-3090ti.md).
// Butterfly of the 8 lanes of group 0 per row, as k_matvec_q8_exp_w32
template <int R>
__device__ __forceinline__ void store_exp_rows(const MatvecArgs& a, float (&acc)[R], int row0, int work_idx) {
    const int j = threadIdx.x & 7;
#pragma unroll
    for (int i = 0; i < R; ++i) {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) acc[i] += __shfl_xor_sync(0xFFu, acc[i], off);
        if (j == 0 && row0 + i < a.out_rows) a.y[static_cast<int64_t>(work_idx) * a.out_rows + row0 + i] = acc[i];
    }
}

template <uint32_t T, int R>
__global__ void k_matvec_q8_exp_w32_rows(MatvecArgs a) {
    const int lane = threadIdx.x & 31, g = lane >> 3, j = lane & 7;
    const int row0 = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * R;
    const uint64_t* grid = stage_iq2xxs_grid<T>();
    if (row0 >= a.out_rows) return;
    const int work_idx = blockIdx.y;
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const uint8_t* base = a.w + static_cast<int64_t>(a.exp_ids[work_idx]) * a.exp_bytes;
    const int n_sb = a.k >> 8;
    const int8_t* xb = a.xq + static_cast<int64_t>(x_idx) * a.k;
    const Q8Meta* mb = a.meta + static_cast<int64_t>(x_idx) * (a.k >> 5);
    float acc[R] = {};
    for (int sb0 = 0; sb0 < n_sb; sb0 += 4) {
        const int sb = sb0 + g;
        float r[R] = {}, md = 0.0f;
        if (sb < n_sb) {
            const int sub = sb * 8 + j;
            Dec32 o[R];
#pragma unroll
            for (int i = 0; i < R; ++i)
                decode_sub_g<T>(base + static_cast<int64_t>(min(row0 + i, a.out_rows - 1)) * a.row_bytes, sub, o[i],
                                grid);
            int32_t xi[8];
            load_x_sub(xb, sub, xi);
            const Q8Meta m = mb[sub];
            md = m.d;
#pragma unroll
            for (int i = 0; i < R; ++i) r[i] = sub_dot_r<T>(o[i], xi, m);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float dk = __shfl_sync(0xFFFFFFFFu, md, j + 8 * k);
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const float rk = __shfl_sync(0xFFFFFFFFu, r[i], j + 8 * k);
                if (g == 0 && (sb0 + k) < n_sb) acc[i] = fmaf(dk, rk, acc[i]);
            }
        }
    }
    if (g == 0) store_exp_rows<R>(a, acc, row0, work_idx);
}

// IQ2_XXS from 32-bit loads: the 66-byte super-blocks start at 0 or 2 modulo 4, the scale and the 8 bytes of a
// sub-block are read as aligned words and shifted (4 loads instead of 6 half-word and byte loads). Needs a 4-byte
// aligned row (iq2xxs_words_usable); the bits are those of decode_iq2xxs.
__device__ __forceinline__ void decode_iq2xxs_al(const uint8_t* row, int sub, Dec32& o, const uint64_t* grid) {
    const uint8_t* b = row + (sub >> 3) * 66;
    const int ib = sub & 7;
    const bool odd = (reinterpret_cast<uintptr_t>(b) & 2) != 0;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(b) & ~static_cast<uintptr_t>(3));
    const int i0 = odd ? 1 + 2 * ib : 2 * ib;
    const uint32_t w0 = wp[0], wa = wp[i0], wb = wp[i0 + 1];
    uint32_t hc = 0;
    if (!odd) hc = *reinterpret_cast<const uint16_t*>(wp + i0 + 2);
    const uint32_t d_bits = odd ? (w0 >> 16) : (w0 & 0xFFFFu);
    const uint32_t q4 = odd ? wa : __funnelshift_r(wa, wb, 16);
    const uint32_t aux = odd ? wb : ((wb >> 16) | (hc << 16));
    decode_iq2xxs_words(d_bits, q4, aux, o, grid);
}

inline bool iq2xxs_words_usable(const MatvecArgs& a) {
    return ((a.row_bytes | a.exp_bytes | reinterpret_cast<uintptr_t>(a.w)) & 3) == 0;
}

// k_matvec_q8_exp_w32_rows with decode_iq2xxs_al
template <uint32_t T, int R>
__global__ void k_matvec_q8_exp_w32_rows_al(MatvecArgs a) {
    const int lane = threadIdx.x & 31, g = lane >> 3, j = lane & 7;
    const int row0 = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * R;
    const uint64_t* grid = stage_iq2xxs_grid<T>();
    if (row0 >= a.out_rows) return;
    const int work_idx = blockIdx.y;
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const uint8_t* base = a.w + static_cast<int64_t>(a.exp_ids[work_idx]) * a.exp_bytes;
    const int n_sb = a.k >> 8;
    const int8_t* xb = a.xq + static_cast<int64_t>(x_idx) * a.k;
    const Q8Meta* mb = a.meta + static_cast<int64_t>(x_idx) * (a.k >> 5);
    float acc[R] = {};
    for (int sb0 = 0; sb0 < n_sb; sb0 += 4) {
        const int sb = sb0 + g;
        float r[R] = {}, md = 0.0f;
        if (sb < n_sb) {
            const int sub = sb * 8 + j;
            Dec32 o[R];
#pragma unroll
            for (int i = 0; i < R; ++i)
                decode_iq2xxs_al(base + static_cast<int64_t>(min(row0 + i, a.out_rows - 1)) * a.row_bytes, sub, o[i],
                                 grid);
            int32_t xi[8];
            load_x_sub(xb, sub, xi);
            const Q8Meta m = mb[sub];
            md = m.d;
#pragma unroll
            for (int i = 0; i < R; ++i) r[i] = sub_dot_r<T>(o[i], xi, m);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float dk = __shfl_sync(0xFFFFFFFFu, md, j + 8 * k);
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const float rk = __shfl_sync(0xFFFFFFFFu, r[i], j + 8 * k);
                if (g == 0 && (sb0 + k) < n_sb) acc[i] = fmaf(dk, rk, acc[i]);
            }
        }
    }
    if (g == 0) store_exp_rows<R>(a, acc, row0, work_idx);
}

constexpr int kExpRows = 4;  // rows per warp of the IQ2_XXS experts (test_cuda_matvec --bench)
// From this many tokens the experts read their weights as aligned words (8 tokens: 633 -> 663 and 659 -> 683 GB/s; one
// token: 3 % slower; research/measurements/2026-11-29-cuda-w20c-3090ti.md, section 10)
constexpr int kExpWordsMinNb = 6;

// The routed IQ2_XXS experts: R rows per warp, as aligned words from kExpWordsMinNb tokens on
template <uint32_t T>
inline void launch_exp_iq2xxs_rows(const MatvecArgs& a, int nw, cudaStream_t st) {
    const dim3 grid((a.out_rows + 4 * kExpRows - 1) / (4 * kExpRows), nw);
    if (a.nb >= kExpWordsMinNb && iq2xxs_words_usable(a))
        k_matvec_q8_exp_w32_rows_al<T, kExpRows><<<grid, 128, 0, st>>>(a);
    else
        k_matvec_q8_exp_w32_rows<T, kExpRows><<<grid, 128, 0, st>>>(a);
}

}  // namespace tona::cuda::kern
