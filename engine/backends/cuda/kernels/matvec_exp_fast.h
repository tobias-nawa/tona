// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Bit-exact warp-coalesced CUDA expert decode matvec kernels (exact L = 8 sequential sub-block fmaf order).
// Matches tona::cpu::experts_ffn_fix bit-for-bit across all K for placement-invariant resident/offloaded decode.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/dequant_q8_staged.h"
#include "backends/cuda/kernels/matvec_dense_fast.h"
#include "backends/cuda/kernels/subwarp_mask.h"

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

// Bit-exact coalesced Q4_K expert body (L = 8, 4 rows/warp): best for short K = 512.
__device__ __forceinline__ void q4k_exp_l8_coal_body(const MatvecArgs& a) {
    const int lane = threadIdx.x & 31;
    const int j = lane & 7;
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * 4 + (lane >> 3);
    const bool valid_row = (row < a.out_rows);
    const int work_idx = blockIdx.y;
    const int exp_id = a.exp_ids[work_idx];
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const Q4kSbCtx ctx{
        exp_base(a, exp_id) + static_cast<int64_t>(row) * a.row_bytes,
        a.xq + static_cast<int64_t>(x_idx) * a.k,
        a.meta + static_cast<int64_t>(x_idx) * (a.k >> 5),
    };
    const int n_sb = a.k >> 8;
    float acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const float2 rm = q4k_sb_r_exact(ctx, sb, valid_row, j);
        if (valid_row) acc = fmaf(rm.y, rm.x, acc);
    }
    const uint32_t mask = subwarp_lane_mask(8, lane);
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) acc += __shfl_xor_sync(mask, acc, off);
    if (valid_row && j == 0) a.y[static_cast<int64_t>(work_idx) * a.out_rows + row] = acc;
}

static __global__ void k_q4k_exp_l8_coal(MatvecArgs a) { q4k_exp_l8_coal_body(a); }

// Bit-exact 1-warp-per-row coalesced Q4_K expert body (4 super-blocks/iter, exact L = 8 sequential fmaf order).
__device__ __forceinline__ void q4k_exp_w32_coal_body(const MatvecArgs& a) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int j = lane & 7;
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row >= a.out_rows) return;
    const int work_idx = blockIdx.y;
    const int exp_id = a.exp_ids[work_idx];
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const Q4kSbCtx ctx{
        exp_base(a, exp_id) + static_cast<int64_t>(row) * a.row_bytes,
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

static __global__ void k_q4k_exp_w32_coal(MatvecArgs a) { q4k_exp_w32_coal_body(a); }

// Bit-exact warp-staged SMEM Q6_K expert body (zero LDG.U16, exact L = 8 sequential fmaf order).
__device__ __forceinline__ void q6k_exp_smem_body(const MatvecArgs& a) {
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
    const uint8_t* row_ptr = exp_base(a, exp_id) + static_cast<int64_t>(row) * a.row_bytes;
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

static __global__ void k_q6k_exp_smem(MatvecArgs a) { q6k_exp_smem_body(a); }

// Bit-exact 2-row-per-warp SMEM Q6_K expert kernel: eliminates 50% idle warp lanes in k_q6k_exp_smem
// (g = 0,1 decode row0; g = 2,3 decode row1 in parallel; exact L = 8 sequential fmaf order).
static __global__ void k_q6k_exp_smem_2r(MatvecArgs a) {
    __shared__ uint32_t s_buf[4][2][108];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_loc = lane >> 4;
    const int g_loc = (lane >> 3) & 1;
    const int j = lane & 7;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    if (row0 >= a.out_rows) return;
    const int work_idx = blockIdx.y;
    const int exp_id = a.exp_ids[work_idx];
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const uint8_t* base = exp_base(a, exp_id);
    const uint8_t* rp0 = base + static_cast<int64_t>(row0) * a.row_bytes;
    const uint8_t* rp1 = base + static_cast<int64_t>(min(row0 + 1, a.out_rows - 1)) * a.row_bytes;
    const int n_sb = a.k >> 8;
    const int8_t* xb = a.xq + static_cast<int64_t>(x_idx) * a.k;
    const Q8Meta* mb = a.meta + static_cast<int64_t>(x_idx) * (a.k >> 5);
    uint32_t* sw0 = s_buf[warp][0];
    uint32_t* sw1 = s_buf[warp][1];
    float acc = 0.0f;
    for (int sb0 = 0; sb0 < n_sb; sb0 += 2) {
        const uint32_t* s0 = reinterpret_cast<const uint32_t*>(rp0 + sb0 * 210);
        const uint32_t* s1 = reinterpret_cast<const uint32_t*>(rp1 + sb0 * 210);
        sw0[lane] = __ldg(&s0[lane]);
        sw0[lane + 32] = __ldg(&s0[lane + 32]);
        sw0[lane + 64] = __ldg(&s0[lane + 64]);
        if (lane < 9) sw0[lane + 96] = __ldg(&s0[lane + 96]);
        sw1[lane] = __ldg(&s1[lane]);
        sw1[lane + 32] = __ldg(&s1[lane + 32]);
        sw1[lane + 64] = __ldg(&s1[lane + 64]);
        if (lane < 9) sw1[lane + 96] = __ldg(&s1[lane + 96]);
        __syncwarp();
        const int sub = (sb0 + g_loc) * 8 + j;
        Dec32 o{};
        decode_sub_q8<14>(reinterpret_cast<const uint8_t*>(s_buf[warp][r_loc]), g_loc * 8 + j, o);
        int32_t xi[8];
        load_x_sub(xb, sub, xi);
        const Q8Meta m = mb[sub];
        const float r = sub_dot_r<14>(o, xi, m);
        const float r0 = __shfl_sync(0xFFFFFFFFu, r, r_loc * 16 + j);
        const float d0 = __shfl_sync(0xFFFFFFFFu, m.d, r_loc * 16 + j);
        const float r1 = __shfl_sync(0xFFFFFFFFu, r, r_loc * 16 + 8 + j);
        const float d1 = __shfl_sync(0xFFFFFFFFu, m.d, r_loc * 16 + 8 + j);
        if (g_loc == 0) {
            acc = fmaf(d0, r0, acc);
            acc = fmaf(d1, r1, acc);
        }
        __syncwarp();
    }
    if (g_loc == 0) {
        const uint32_t mask = subwarp_lane_mask(8, lane);
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) acc += __shfl_xor_sync(mask, acc, off);
        if (j == 0 && row0 + r_loc < a.out_rows) a.y[static_cast<int64_t>(work_idx) * a.out_rows + row0 + r_loc] = acc;
    }
}

// Bit-exact multi-row L = 8 expert matvec for 32/64-weight block formats (IQ4_NL type 20, Q2_0 type 42):
// shares xq/meta across R rows and keeps R row reads in flight; exact same fmaf order as k_matvec_q8_exp<T, 8>.
template <uint32_t T, int R>
__global__ void k_matvec_q8_exp_l8_rows(MatvecArgs a) {
    const int lane = threadIdx.x & 31, j = lane & 7;
    const int row0 = ((blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * 4 + (lane >> 3)) * R;
    if (row0 >= a.out_rows) return;
    const int work_idx = blockIdx.y;
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const uint8_t* base = exp_base(a, a.exp_ids[work_idx]);
    const uint8_t* rp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) rp[r] = base + static_cast<int64_t>(min(row0 + r, a.out_rows - 1)) * a.row_bytes;
    const int subs = a.k / 32;
    const int8_t* xb = a.xq + static_cast<int64_t>(x_idx) * a.k;
    const Q8Meta* mb = a.meta + static_cast<int64_t>(x_idx) * subs;
    float acc[R] = {};
    for (int sub = j; sub < subs; sub += 8) {
        Dec32 o[R];
#pragma unroll
        for (int r = 0; r < R; ++r) decode_sub_q8<T>(rp[r], sub, o[r]);
        int32_t xi[8];
        load_x_sub(xb, sub, xi);
        const Q8Meta m = mb[sub];
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = apply_sub_q8<T>(o[r], xi, m, acc[r]);
    }
    const uint32_t mask = subwarp_lane_mask(8, lane);
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) acc[r] += __shfl_xor_sync(mask, acc[r], off);
        if (j == 0 && row0 + r < a.out_rows) a.y[static_cast<int64_t>(work_idx) * a.out_rows + row0 + r] = acc[r];
    }
}

// Bit-exact 1-warp-per-row expert matvec for 256-elem super-block formats (exact L = 8 sequential fmaf order).
template <uint32_t T>
__global__ void k_matvec_q8_exp_w32(MatvecArgs a) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int j = lane & 7;
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const void* grid = stage_iq2xxs_grid<T>();
    if (row >= a.out_rows) return;
    const int work_idx = blockIdx.y;
    const int exp_id = a.exp_ids[work_idx];
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const uint8_t* row_ptr = exp_base(a, exp_id) + static_cast<int64_t>(row) * a.row_bytes;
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
    const void* grid = stage_iq_grid<T>();
    if (row0 >= a.out_rows) return;
    const int work_idx = blockIdx.y;
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const uint8_t* base = exp_base(a, a.exp_ids[work_idx]);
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

struct ExpPairArgs {
    MatvecArgs a0;
    const uint8_t* w1;
    float* y1;
    int64_t row_bytes1;
    int64_t exp_bytes1;
    int out_rows1;
};

// Paired 1-warp-per-row expert matvec (gate + up on the same xq/meta, blockIdx.z = 0/1); bit-identical to two
// k_matvec_q8_exp_w32 launches.
template <uint32_t T>
__global__ void k_matvec_q8_exp_w32_pair(ExpPairArgs p) {
    const int lane = threadIdx.x & 31, g = lane >> 3, j = lane & 7;
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const void* grid = stage_iq_grid<T>();
    const uint8_t* w = p.a0.w;
    float* y = p.a0.y;
    int64_t rb = p.a0.row_bytes;
    int64_t eb = p.a0.exp_bytes;
    int out_rows = p.a0.out_rows;
    if (blockIdx.z != 0) {
        w = p.w1;
        y = p.y1;
        rb = p.row_bytes1;
        eb = p.exp_bytes1;
        out_rows = p.out_rows1;
    }
    if (row >= out_rows) return;
    const int work_idx = blockIdx.y;
    const int exp_id = p.a0.exp_ids[work_idx];
    const int x_idx = p.a0.work_x_idx ? p.a0.work_x_idx[work_idx] : (work_idx / p.a0.x_div);
    const uint8_t* row_ptr = w + static_cast<int64_t>(exp_id) * eb + static_cast<int64_t>(row) * rb;
    const int n_sb = p.a0.k >> 8;
    const int8_t* xb = p.a0.xq + static_cast<int64_t>(x_idx) * p.a0.k;
    const Q8Meta* mb = p.a0.meta + static_cast<int64_t>(x_idx) * (p.a0.k >> 5);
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
        if (j == 0) y[static_cast<int64_t>(work_idx) * out_rows + row] = acc;
    }
}

inline bool launch_sb256_exp_w32_pair(uint32_t t0, uint32_t t1, const ExpPairArgs& p, cudaStream_t st) {
    if (t0 != t1 || !p.a0.exp_ids || (p.a0.k & 255) != 0 || p.a0.k < 1024) return false;
    const int nw = (p.a0.n_work > 0) ? p.a0.n_work : (p.a0.nb * p.a0.n_used);
    if (nw <= 0) return true;
    const int max_r = (p.a0.out_rows > p.out_rows1) ? p.a0.out_rows : p.out_rows1;
    const dim3 grid((max_r + 3) / 4, nw, 2);
    switch (t0) {
        case 13:
            k_matvec_q8_exp_w32_pair<13><<<grid, 128, 0, st>>>(p);
            return true;
        case 18:
            k_matvec_q8_exp_w32_pair<18><<<grid, 128, 0, st>>>(p);
            return true;
        case 21:
            k_matvec_q8_exp_w32_pair<21><<<grid, 128, 0, st>>>(p);
            return true;
        case 22:
            k_matvec_q8_exp_w32_pair<22><<<grid, 128, 0, st>>>(p);
            return true;
        case 23:
            k_matvec_q8_exp_w32_pair<23><<<grid, 128, 0, st>>>(p);
            return true;
        default:
            return false;
    }
}

}  // namespace tona::cuda::kern
