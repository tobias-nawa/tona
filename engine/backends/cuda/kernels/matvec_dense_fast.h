// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// High-bandwidth vectorized and warp-coalesced CUDA dense decode matvec kernels (NB = 1..8).
// Dense kernels keep fixed per-lane reduction order across NB = 1..8 for bit-exact width determinism.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/subwarp_mask.h"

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
    int x_div;                                 // input vector index = blockIdx.y / x_div when work_x_idx == nullptr
    int n_work;                                // > 0 overrides nb * n_used grid.y for sparse offload hit worklists
    const uint8_t* const* exp_ptrs = nullptr;  // optional [n_expert] device pointer table (zero-copy offload)
    const uint8_t* host_lo = nullptr;          // the mapped host block of the experts: a pick inside [lo, hi) is staged
    const uint8_t* host_hi = nullptr;
};

__device__ __forceinline__ const uint8_t* exp_base(const MatvecArgs& a, int exp_id) {
    return a.exp_ptrs ? a.exp_ptrs[exp_id] : a.w + static_cast<int64_t>(exp_id) * a.exp_bytes;
}

template <int L, int NB>
__device__ __forceinline__ void reduce_lanes(float (&acc)[NB]) {
    const uint32_t mask = subwarp_lane_mask(L, threadIdx.x & 31);
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#pragma unroll
        for (int off = L / 2; off > 0; off >>= 1) acc[b] += __shfl_xor_sync(mask, acc[b], off);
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

inline bool is_q4k_aligned(const MatvecArgs& a) {
    return (a.k & 255) == 0 && (reinterpret_cast<uintptr_t>(a.w) & 15u) == 0 && (a.row_bytes & 15) == 0 &&
           (!a.exp_ids || (a.exp_bytes & 15) == 0);
}

inline bool is_q6k_aligned(const MatvecArgs& a) {
    return (a.k & 511) == 0 && (reinterpret_cast<uintptr_t>(a.w) & 3u) == 0 && (a.row_bytes & 3) == 0 &&
           (!a.exp_ids || (a.exp_bytes & 3) == 0);
}

inline bool is_f16_v8_aligned(const MatvecArgs& a) {
    return !a.exp_ids && (a.k & 7) == 0 && a.k >= 128 && (reinterpret_cast<uintptr_t>(a.w) & 15u) == 0 &&
           (reinterpret_cast<uintptr_t>(a.xf) & 15u) == 0;
}

// Vectorized uint4 (8 BF16/F16 = 16 B) block-per-row dense matvec: saturates DRAM even at out_rows = 4..320.
template <bool IsBf16, int THREADS, int NB>
__global__ void k_matvec_f16_v8(MatvecArgs a) {
    const int row = blockIdx.x;
    if (row >= a.out_rows) return;
    const int tid = threadIdx.x;
    const uint4* wrow = reinterpret_cast<const uint4*>(a.w + static_cast<int64_t>(row) * a.row_bytes);
    const int k8 = a.k >> 3;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
    for (int i = tid; i < k8; i += THREADS) {
        const uint4 wv = __ldg(&wrow[i]);
        const uint32_t u[4] = {wv.x, wv.y, wv.z, wv.w};
        float wf[8];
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
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const float4* x4 = reinterpret_cast<const float4*>(a.xf + static_cast<int64_t>(b) * a.k);
            const float4 xa = __ldg(&x4[2 * i]);
            const float4 xb = __ldg(&x4[2 * i + 1]);
            acc[b] = fmaf(wf[0], xa.x, acc[b]);
            acc[b] = fmaf(wf[1], xa.y, acc[b]);
            acc[b] = fmaf(wf[2], xa.z, acc[b]);
            acc[b] = fmaf(wf[3], xa.w, acc[b]);
            acc[b] = fmaf(wf[4], xb.x, acc[b]);
            acc[b] = fmaf(wf[5], xb.y, acc[b]);
            acc[b] = fmaf(wf[6], xb.z, acc[b]);
            acc[b] = fmaf(wf[7], xb.w, acc[b]);
        }
    }
    reduce_lanes<32, NB>(acc);
    __shared__ float wsum[NB][THREADS / 32];
    if ((tid & 31) == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) wsum[b][tid >> 5] = acc[b];
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < THREADS / 32; ++w) tot += wsum[b][w];
            a.y[b * a.out_rows + row] = tot;
        }
    }
}

template <bool IsBf16, int NB>
inline void dispatch_f16_v8_nb(const MatvecArgs& a, cudaStream_t st) {
    if (a.k <= 512) {
        k_matvec_f16_v8<IsBf16, 128, NB><<<a.out_rows, 128, 0, st>>>(a);
    } else {
        k_matvec_f16_v8<IsBf16, 256, NB><<<a.out_rows, 256, 0, st>>>(a);
    }
}

template <bool IsBf16>
inline void dispatch_f16_v8(const MatvecArgs& a, cudaStream_t st) {
    switch (a.nb) {
        case 1:
            dispatch_f16_v8_nb<IsBf16, 1>(a, st);
            return;
        case 2:
            dispatch_f16_v8_nb<IsBf16, 2>(a, st);
            return;
        case 3:
            dispatch_f16_v8_nb<IsBf16, 3>(a, st);
            return;
        case 4:
            dispatch_f16_v8_nb<IsBf16, 4>(a, st);
            return;
        case 5:
            dispatch_f16_v8_nb<IsBf16, 5>(a, st);
            return;
        case 6:
            dispatch_f16_v8_nb<IsBf16, 6>(a, st);
            return;
        case 7:
            dispatch_f16_v8_nb<IsBf16, 7>(a, st);
            return;
        default:
            dispatch_f16_v8_nb<IsBf16, 8>(a, st);
            return;
    }
}

// Zero-redundancy coalesced Q4_K dense matvec: 8 lanes load 128 B contiguous uint4 per super-block.
template <int L, int NB>
__device__ __forceinline__ void q4k_dense_coal_body(const MatvecArgs& a) {
    constexpr int kRowsPerWarp = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kRowsPerWarp + (lane / L);
    if (row >= a.out_rows) return;
    const uint8_t* row_ptr = a.w + static_cast<int64_t>(row) * a.row_bytes;
    const int subs = a.k >> 5;
    const int n_sb = a.k >> 8;
    const int sb_stride = L >> 3;
    const int sb0 = j >> 3;
    const int iq = j & 7;
    const int jj = iq >> 1;
    const int hi16 = iq & 1;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
    for (int sb = sb0; sb < n_sb; sb += sb_stride) {
        const uint8_t* bp = row_ptr + sb * 144;
        const uint4 qv = *reinterpret_cast<const uint4*>(bp + 16 + iq * 16);
        int sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
        scale_min_k4(2 * jj, bp + 4, sc0, mn0);
        scale_min_k4(2 * jj + 1, bp + 4, sc1, mn1);
        const float d = fp16_bits_to_f32(ld_u16(bp));
        const float m = -fp16_bits_to_f32(ld_u16(bp + 2));
        const float ds0 = __fmul_rn(d, static_cast<float>(sc0));
        const float dm0 = __fmul_rn(m, static_cast<float>(mn0));
        const float ds1 = __fmul_rn(d, static_cast<float>(sc1));
        const float dm1 = __fmul_rn(m, static_cast<float>(mn1));
        const int sub0 = sb * 8 + 2 * jj;
        const int sub1 = sub0 + 1;
        const int32_t w0[4] = {static_cast<int32_t>(qv.x & 0x0F0F0F0Fu), static_cast<int32_t>(qv.y & 0x0F0F0F0Fu),
                               static_cast<int32_t>(qv.z & 0x0F0F0F0Fu), static_cast<int32_t>(qv.w & 0x0F0F0F0Fu)};
        const int32_t w1[4] = {
            static_cast<int32_t>((qv.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>((qv.y >> 4) & 0x0F0F0F0Fu),
            static_cast<int32_t>((qv.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>((qv.w >> 4) & 0x0F0F0F0Fu)};
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int8_t* xb = a.xq + static_cast<int64_t>(b) * a.k;
            const uint4 x0 = *reinterpret_cast<const uint4*>(xb + sub0 * 32 + hi16 * 16);
            const uint4 x1 = *reinterpret_cast<const uint4*>(xb + sub1 * 32 + hi16 * 16);
            int32_t s0 = dp4a_u8s8(w0[0], static_cast<int32_t>(x0.x), 0);
            s0 = dp4a_u8s8(w0[1], static_cast<int32_t>(x0.y), s0);
            s0 = dp4a_u8s8(w0[2], static_cast<int32_t>(x0.z), s0);
            s0 = dp4a_u8s8(w0[3], static_cast<int32_t>(x0.w), s0);
            int32_t s1 = dp4a_u8s8(w1[0], static_cast<int32_t>(x1.x), 0);
            s1 = dp4a_u8s8(w1[1], static_cast<int32_t>(x1.y), s1);
            s1 = dp4a_u8s8(w1[2], static_cast<int32_t>(x1.z), s1);
            s1 = dp4a_u8s8(w1[3], static_cast<int32_t>(x1.w), s1);
            const Q8Meta m0 = a.meta[b * subs + sub0];
            const Q8Meta m1 = a.meta[b * subs + sub1];
            const float r0 =
                fmaf(dm0, static_cast<float>(hi16 ? m0.s1 : m0.s0), __fmul_rn(ds0, static_cast<float>(s0)));
            const float r1 =
                fmaf(dm1, static_cast<float>(hi16 ? m1.s1 : m1.s0), __fmul_rn(ds1, static_cast<float>(s1)));
            acc[b] = fmaf(m0.d, r0, acc[b]);
            acc[b] = fmaf(m1.d, r1, acc[b]);
        }
    }
    reduce_lanes<L, NB>(acc);
    if (j == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) a.y[b * a.out_rows + row] = acc[b];
    }
}

template <int L, int NB>
__global__ void k_q4k_dense_coal(MatvecArgs a) {
    q4k_dense_coal_body<L, NB>(a);
}

template <int NB>
inline void dispatch_q4k_dense_lanes(const MatvecArgs& a, cudaStream_t st) {
    if (a.k >= 1024) {
        k_q4k_dense_coal<32, NB><<<(a.out_rows + 3) / 4, 128, 0, st>>>(a);
    } else {
        k_q4k_dense_coal<16, NB><<<(a.out_rows + 7) / 8, 128, 0, st>>>(a);
    }
}

inline void dispatch_q4k_dense(const MatvecArgs& a, cudaStream_t st) {
    switch (a.nb) {
        case 1:
            dispatch_q4k_dense_lanes<1>(a, st);
            return;
        case 2:
            dispatch_q4k_dense_lanes<2>(a, st);
            return;
        case 3:
            dispatch_q4k_dense_lanes<3>(a, st);
            return;
        case 4:
            dispatch_q4k_dense_lanes<4>(a, st);
            return;
        case 5:
            dispatch_q4k_dense_lanes<5>(a, st);
            return;
        case 6:
            dispatch_q4k_dense_lanes<6>(a, st);
            return;
        case 7:
            dispatch_q4k_dense_lanes<7>(a, st);
            return;
        default:
            dispatch_q4k_dense_lanes<8>(a, st);
            return;
    }
}

// Warp-staged SMEM Q6_K dense matvec: 4 coalesced uint32 loads/lane stage 2 super-blocks (420 B), zero LDG.U16.
template <int NB>
__device__ __forceinline__ void q6k_dense_smem_body(const MatvecArgs& a) {
    __shared__ uint32_t s_buf[4][108];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= a.out_rows) return;
    const uint8_t* row_ptr = a.w + static_cast<int64_t>(row) * a.row_bytes;
    const int subs = a.k >> 5;
    const int n_sb = a.k >> 8;
    uint32_t* sw = s_buf[warp];
    const uint8_t* sb_bytes = reinterpret_cast<const uint8_t*>(sw);
    const int sb_local = lane >> 4;
    const int iq = lane & 15;
    const int ib = iq >> 1;
    const int hi16 = iq & 1;
    const int half = ib >> 2;
    const int part = ib & 3;
    const int nsh = (part >= 2) ? 4 : 0;
    const int hsh = 2 * part;
    const int ql_off = 64 * half + (part & 1) * 32 + hi16 * 16;
    const int qh_off = 128 + 32 * half + hi16 * 16;
    const int sc_off = 192 + 8 * half + 2 * part + hi16;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
    for (int sb = 0; sb < n_sb; sb += 2) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(row_ptr + sb * 210);
        sw[lane] = __ldg(&src[lane]);
        sw[lane + 32] = __ldg(&src[lane + 32]);
        sw[lane + 64] = __ldg(&src[lane + 64]);
        if (lane < 9) sw[lane + 96] = __ldg(&src[lane + 96]);
        __syncwarp();
        const uint8_t* bp = sb_bytes + sb_local * 210;
        const int sub = (sb + sb_local) * 8 + ib;
        int32_t wv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lv = (ld_u32_a2(bp + ql_off + 4 * k) >> nsh) & 0x0F0F0F0Fu;
            const uint32_t hv = ((ld_u32_a2(bp + qh_off + 4 * k) >> hsh) & 0x03030303u) << 4;
            wv[k] = static_cast<int32_t>(lv | hv);
        }
        const float s = __fmul_rn(fp16_bits_to_f32(ld_u16(bp + 208)),
                                  static_cast<float>(reinterpret_cast<const int8_t*>(bp)[sc_off]));
        const float b32 = __fmul_rn(-32.0f, s);
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const uint4 xv =
                *reinterpret_cast<const uint4*>(a.xq + static_cast<int64_t>(b) * a.k + sub * 32 + hi16 * 16);
            int32_t dot = dp4a_u8s8(wv[0], static_cast<int32_t>(xv.x), 0);
            dot = dp4a_u8s8(wv[1], static_cast<int32_t>(xv.y), dot);
            dot = dp4a_u8s8(wv[2], static_cast<int32_t>(xv.z), dot);
            dot = dp4a_u8s8(wv[3], static_cast<int32_t>(xv.w), dot);
            const Q8Meta m = a.meta[b * subs + sub];
            const float r = fmaf(b32, static_cast<float>(hi16 ? m.s1 : m.s0), __fmul_rn(s, static_cast<float>(dot)));
            acc[b] = fmaf(m.d, r, acc[b]);
        }
        __syncwarp();
    }
    reduce_lanes<32, NB>(acc);
    if (lane == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) a.y[b * a.out_rows + row] = acc[b];
    }
}

template <int NB>
__global__ void k_q6k_dense_smem(MatvecArgs a) {
    q6k_dense_smem_body<NB>(a);
}

inline void dispatch_q6k_dense(const MatvecArgs& a, cudaStream_t st) {
    const int blocks = (a.out_rows + 3) / 4;
    switch (a.nb) {
        case 1:
            k_q6k_dense_smem<1><<<blocks, 128, 0, st>>>(a);
            return;
        case 2:
            k_q6k_dense_smem<2><<<blocks, 128, 0, st>>>(a);
            return;
        case 3:
            k_q6k_dense_smem<3><<<blocks, 128, 0, st>>>(a);
            return;
        case 4:
            k_q6k_dense_smem<4><<<blocks, 128, 0, st>>>(a);
            return;
        case 5:
            k_q6k_dense_smem<5><<<blocks, 128, 0, st>>>(a);
            return;
        case 6:
            k_q6k_dense_smem<6><<<blocks, 128, 0, st>>>(a);
            return;
        case 7:
            k_q6k_dense_smem<7><<<blocks, 128, 0, st>>>(a);
            return;
        default:
            k_q6k_dense_smem<8><<<blocks, 128, 0, st>>>(a);
            return;
    }
}

// Threads per block of the quantized matvecs; the per-row reduction order does not depend on it. More, smaller blocks
// keep all SMs busy on small matrices: 64 measured best on the 128-SM RTX 4090, 128 on the 36..48-SM parts.
inline int matvec_block_threads() {
    static const int threads = [] {
        int dev = 0;
        int sms = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        return sms >= 100 ? 64 : 128;
    }();
    return threads;
}

// True when launch_matvec takes a coalesced dense kernel for this matrix; callers that fuse launches must then keep
// the same kernel so that the reduction order does not depend on the batch width.
inline bool q8_dense_fast_applies(uint32_t type, const MatvecArgs& a) {
    if (a.exp_ids) return false;
    return (type == 12 && a.k >= 512 && is_q4k_aligned(a)) || (type == 14 && is_q6k_aligned(a));
}

}  // namespace tona::cuda::kern
