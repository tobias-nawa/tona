// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Fused decode Q8 activations (SiLU*mul+Q8, attn-gate+Q8) and paired matvecs (gate+up, K+V, beta+alpha) for high SM
// occupancy on 128-SM GPUs. Bit-identical per-row reduction and Q8_1 quantization to the standalone kernels.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/kernels/moe_ops.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/subwarp_mask.h"

namespace tona::cuda::kern {

__device__ __forceinline__ void quantize_warp_q8(float v, int sub_global, int lane, int8_t* xq, Q8Meta* meta) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = __fdiv_rn(amax, 127.0f);
    const int32_t q = (d > 0.0f) ? max(-127, min(127, __float2int_rn(__fdiv_rn(v, d)))) : 0;
    xq[sub_global * 32 + lane] = static_cast<int8_t>(q);
    int32_t hsum = q;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, off);
    const int32_t s0 = __shfl_sync(0xFFFFFFFFu, hsum, 0);
    const int32_t s1 = __shfl_sync(0xFFFFFFFFu, hsum, 16);
    if (lane == 0) meta[sub_global] = {d, static_cast<int16_t>(s0), static_cast<int16_t>(s1)};
}

struct SiluMulQ8Args {
    const float* g;
    const float* u;
    float* act;
    int8_t* xq;
    Q8Meta* meta;
    int k;
    int n_vecs;
};

template <bool Det>
static __global__ void k_silu_mul_q8(SiluMulQ8Args a) {
    const int sub_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int subs = a.k >> 5;
    if (sub_global >= a.n_vecs * subs) return;
    const int lane = threadIdx.x & 31;
    const int idx = sub_global * 32 + lane;
    const float gv = a.g[idx];
    const float v = (Det ? det_silu(gv) : op_silu(gv)) * a.u[idx];
    if (a.act) a.act[idx] = v;
    quantize_warp_q8(v, sub_global, lane, a.xq, a.meta);
}

inline void launch_silu_mul_q8(bool det, const SiluMulQ8Args& a, cudaStream_t st) {
    if (a.k >= 32 && (a.k & 31) == 0) {
        const int total_subs = a.n_vecs * (a.k >> 5);
        const int blks = (total_subs + 3) / 4;
        if (det) {
            k_silu_mul_q8<true><<<blks, 128, 0, st>>>(a);
        } else {
            k_silu_mul_q8<false><<<blks, 128, 0, st>>>(a);
        }
        return;
    }
    const int n = a.n_vecs * a.k;
    if (det) {
        k_silu_mul_det<<<(n + 255) / 256, 256, 0, st>>>(a.g, a.u, a.act, n);
    } else {
        k_silu_mul<<<(n + 255) / 256, 256, 0, st>>>(a.g, a.u, a.act, n);
    }
    launch_quantize_q8(a.act, a.xq, a.meta, a.k, a.n_vecs, st);
}

static __global__ void k_attn_gate_q8(float* __restrict__ out, const float* __restrict__ gate, int8_t* __restrict__ xq,
                                      Q8Meta* __restrict__ meta, int k, int nb) {
    const int sub_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int subs = k >> 5;
    if (sub_global >= nb * subs) return;
    const int lane = threadIdx.x & 31;
    const int idx = sub_global * 32 + lane;
    const float g = gate[idx];
    const float v = out[idx] * (1.0f / (1.0f + expf(-g)));
    out[idx] = v;
    quantize_warp_q8(v, sub_global, lane, xq, meta);
}

struct AttnGateQ8Args {
    float* out;
    const float* gate;
    int8_t* xq;
    Q8Meta* meta;
    int k;
    int nb;
};

inline void launch_attn_gate_q8(const AttnGateQ8Args& g, cudaStream_t st) {
    if (g.k >= 32 && (g.k & 31) == 0) {
        const int total_subs = g.nb * (g.k >> 5);
        k_attn_gate_q8<<<(total_subs + 3) / 4, 128, 0, st>>>(g.out, g.gate, g.xq, g.meta, g.k, g.nb);
        return;
    }
    k_attn_gate<<<(g.nb * g.k + 255) / 256, 256, 0, st>>>(g.out, g.gate, g.nb * g.k);
    launch_quantize_q8(g.out, g.xq, g.meta, g.k, g.nb, st);
}

struct MatvecPairArgs {
    MatvecArgs a0;
    const uint8_t* w1;
    float* y1;
    int64_t row_bytes1;
    int64_t exp_bytes1;
    int out_rows1;
};

template <uint32_t T, int L, int NB>
__global__ void k_matvec_q8_pair(MatvecPairArgs p) {
    const bool second = (blockIdx.z != 0);
    const uint8_t* w = second ? p.w1 : p.a0.w;
    float* y = second ? p.y1 : p.a0.y;
    const int64_t rb = second ? p.row_bytes1 : p.a0.row_bytes;
    const int out_rows = second ? p.out_rows1 : p.a0.out_rows;
    constexpr int kRowsPerWarp = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kRowsPerWarp + (lane / L);
    if (row >= out_rows) return;
    const uint8_t* row_ptr = w + static_cast<int64_t>(row) * rb;
    const int subs = p.a0.k / 32;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
    for (int sub0 = j; sub0 < subs; sub0 += 2 * L) {
        Dec32 o0{};
        Dec32 o1{};
        decode_sub_q8<T>(row_ptr, sub0, o0);
        const bool has1 = (sub0 + L < subs);
        if (has1) decode_sub_q8<T>(row_ptr, sub0 + L, o1);
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            int32_t xi0[8];
            load_x_sub(p.a0.xq + b * p.a0.k, sub0, xi0);
            acc[b] = apply_sub_q8<T>(o0, xi0, p.a0.meta[b * subs + sub0], acc[b]);
            if (has1) {
                int32_t xi1[8];
                load_x_sub(p.a0.xq + b * p.a0.k, sub0 + L, xi1);
                acc[b] = apply_sub_q8<T>(o1, xi1, p.a0.meta[b * subs + sub0 + L], acc[b]);
            }
        }
    }
    reduce_lanes<L, NB>(acc);
    if (j == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) y[b * out_rows + row] = acc[b];
    }
}

template <uint32_t T, int L>
__global__ void k_matvec_q8_exp_pair(MatvecPairArgs p) {
    const bool second = (blockIdx.z != 0);
    const uint8_t* w = second ? p.w1 : p.a0.w;
    float* y = second ? p.y1 : p.a0.y;
    const int64_t rb = second ? p.row_bytes1 : p.a0.row_bytes;
    const int64_t eb = second ? p.exp_bytes1 : p.a0.exp_bytes;
    const int out_rows = second ? p.out_rows1 : p.a0.out_rows;
    constexpr int kRowsPerWarp = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kRowsPerWarp + (lane / L);
    if (row >= out_rows) return;
    const int work_idx = blockIdx.y;
    const int exp_id = p.a0.exp_ids[work_idx];
    const int x_idx = p.a0.work_x_idx ? p.a0.work_x_idx[work_idx] : (work_idx / p.a0.x_div);
    const uint8_t* row_ptr = w + static_cast<int64_t>(exp_id) * eb + static_cast<int64_t>(row) * rb;
    const int subs = p.a0.k / 32;
    const int8_t* xb = p.a0.xq + static_cast<int64_t>(x_idx) * p.a0.k;
    const Q8Meta* mb = p.a0.meta + static_cast<int64_t>(x_idx) * subs;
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
    const uint32_t mask = subwarp_lane_mask(L, lane);
#pragma unroll
    for (int off = L / 2; off > 0; off >>= 1) acc += __shfl_xor_sync(mask, acc, off);
    if (j == 0) y[static_cast<int64_t>(work_idx) * out_rows + row] = acc;
}

template <uint32_t T, int NB>
inline void dispatch_q8_pair_lanes(const MatvecPairArgs& p, cudaStream_t st) {
    const int max_r = (p.a0.out_rows > p.out_rows1) ? p.a0.out_rows : p.out_rows1;
    const int threads = 64;
    if (p.a0.k <= 512) {
        constexpr int L = 8;
        const int rows_blk = (threads / 32) * (32 / L);
        k_matvec_q8_pair<T, L, NB><<<dim3((max_r + rows_blk - 1) / rows_blk, 1, 2), threads, 0, st>>>(p);
    } else {
        constexpr int L = 16;
        const int rows_blk = (threads / 32) * (32 / L);
        k_matvec_q8_pair<T, L, NB><<<dim3((max_r + rows_blk - 1) / rows_blk, 1, 2), threads, 0, st>>>(p);
    }
}

template <uint32_t T>
inline bool launch_q8_pair_typed(const MatvecPairArgs& p, cudaStream_t st) {
    if (p.a0.exp_ids) {
        const int nw = (p.a0.n_work > 0) ? p.a0.n_work : (p.a0.nb * p.a0.n_used);
        if (nw <= 0) return true;
        const int max_r = (p.a0.out_rows > p.out_rows1) ? p.a0.out_rows : p.out_rows1;
        const int threads = 64;
        const int rows_blk = (threads / 32) * 4;
        k_matvec_q8_exp_pair<T, 8><<<dim3((max_r + rows_blk - 1) / rows_blk, nw, 2), threads, 0, st>>>(p);
        return true;
    }
    if (p.a0.nb > 4) return false;
    switch (p.a0.nb) {
        case 1:
            dispatch_q8_pair_lanes<T, 1>(p, st);
            return true;
        case 2:
            dispatch_q8_pair_lanes<T, 2>(p, st);
            return true;
        case 3:
            dispatch_q8_pair_lanes<T, 3>(p, st);
            return true;
        case 4:
            dispatch_q8_pair_lanes<T, 4>(p, st);
            return true;
        default:
            return false;
    }
}

template <int L, int NB>
__global__ void k_matvec_f32_v4_pair(MatvecPairArgs p) {
    const bool second = (blockIdx.z != 0);
    const uint8_t* w = second ? p.w1 : p.a0.w;
    float* y = second ? p.y1 : p.a0.y;
    const int64_t rb = second ? p.row_bytes1 : p.a0.row_bytes;
    const int out_rows = second ? p.out_rows1 : p.a0.out_rows;
    constexpr int kRowsPerWarp = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kRowsPerWarp + (lane / L);
    if (row >= out_rows) return;
    const float4* wrow = reinterpret_cast<const float4*>(w + static_cast<int64_t>(row) * rb);
    const int k4 = p.a0.k / 4;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
    for (int i = j; i < k4; i += L) {
        const float4 wv = wrow[i];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const float4 xv = reinterpret_cast<const float4*>(p.a0.xf + b * p.a0.k)[i];
            acc[b] = fmaf(wv.x, xv.x, acc[b]);
            acc[b] = fmaf(wv.y, xv.y, acc[b]);
            acc[b] = fmaf(wv.z, xv.z, acc[b]);
            acc[b] = fmaf(wv.w, xv.w, acc[b]);
        }
    }
    reduce_lanes<L, NB>(acc);
    if (j == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) y[b * out_rows + row] = acc[b];
    }
}

inline bool launch_f32_pair(const MatvecPairArgs& p, cudaStream_t st) {
    if (p.a0.exp_ids || (p.a0.k % 4) != 0 || p.a0.nb > 4) return false;
    const int max_r = (p.a0.out_rows > p.out_rows1) ? p.a0.out_rows : p.out_rows1;
    const dim3 grid((max_r + 3) / 4, 1, 2);
    switch (p.a0.nb) {
        case 1:
            k_matvec_f32_v4_pair<32, 1><<<grid, 128, 0, st>>>(p);
            return true;
        case 2:
            k_matvec_f32_v4_pair<32, 2><<<grid, 128, 0, st>>>(p);
            return true;
        case 3:
            k_matvec_f32_v4_pair<32, 3><<<grid, 128, 0, st>>>(p);
            return true;
        case 4:
            k_matvec_f32_v4_pair<32, 4><<<grid, 128, 0, st>>>(p);
            return true;
        default:
            return false;
    }
}

// Second matrix of a pair as plain MatvecArgs (same input, own weights, output and row count).
__host__ __device__ inline MatvecArgs pair_second_args(const MatvecPairArgs& p) {
    MatvecArgs a1 = p.a0;
    a1.w = p.w1;
    a1.y = p.y1;
    a1.row_bytes = p.row_bytes1;
    a1.exp_bytes = p.exp_bytes1;
    a1.out_rows = p.out_rows1;
    return a1;
}

// Paired coalesced dense kernels run the very same bodies as the single launches, so a pair and two single launches
// give identical bits at every batch width.
template <int L, int NB>
__global__ void k_q4k_dense_coal_pair(MatvecPairArgs p) {
    q4k_dense_coal_body<L, NB>(blockIdx.z != 0 ? pair_second_args(p) : p.a0);
}

template <int NB>
__global__ void k_q6k_dense_smem_pair(MatvecPairArgs p) {
    q6k_dense_smem_body<NB>(blockIdx.z != 0 ? pair_second_args(p) : p.a0);
}

template <int NB>
inline void dispatch_dense_pair_nb(uint32_t type, const MatvecPairArgs& p, cudaStream_t st) {
    const int max_r = (p.a0.out_rows > p.out_rows1) ? p.a0.out_rows : p.out_rows1;
    if (type == 14) {
        k_q6k_dense_smem_pair<NB><<<dim3((max_r + 3) / 4, 1, 2), 128, 0, st>>>(p);
    } else if (p.a0.k >= 1024) {
        k_q4k_dense_coal_pair<32, NB><<<dim3((max_r + 3) / 4, 1, 2), 128, 0, st>>>(p);
    } else {
        k_q4k_dense_coal_pair<16, NB><<<dim3((max_r + 7) / 8, 1, 2), 128, 0, st>>>(p);
    }
}

// Pair launch for two dense Q4_K / Q6_K matrices that both take the coalesced kernels; false when either does not.
inline bool launch_dense_fast_pair(uint32_t type, const MatvecPairArgs& p, cudaStream_t st) {
    if (!q8_dense_fast_applies(type, p.a0) || !q8_dense_fast_applies(type, pair_second_args(p))) return false;
    switch (p.a0.nb) {
        case 1:
            dispatch_dense_pair_nb<1>(type, p, st);
            return true;
        case 2:
            dispatch_dense_pair_nb<2>(type, p, st);
            return true;
        case 3:
            dispatch_dense_pair_nb<3>(type, p, st);
            return true;
        case 4:
            dispatch_dense_pair_nb<4>(type, p, st);
            return true;
        case 5:
            dispatch_dense_pair_nb<5>(type, p, st);
            return true;
        case 6:
            dispatch_dense_pair_nb<6>(type, p, st);
            return true;
        case 7:
            dispatch_dense_pair_nb<7>(type, p, st);
            return true;
        default:
            dispatch_dense_pair_nb<8>(type, p, st);
            return true;
    }
}

// The GB10 (sm_121) reads the experts' gate and up faster in two launches of the 1-warp expert kernels than in one
// paired grid: Ornith decode +4.5 % (B=1) and +9 % (B=8) there
// (research/measurements/2026-11-29-cuda-spark-unified.md); the other GPUs keep the paired launch
inline bool expert_pair_enabled() {
    static const bool on = [] {
        int dev = 0, major = 0, minor = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        return !(major == 12 && minor == 1);
    }();
    return on;
}

// Paired coalesced Q4_K / Q6_K expert kernels run the exact same bodies as the single launches (L = 8 sequential fmaf
// order matching tona::cpu::experts_ffn_fix bit-for-bit).
static __global__ void k_q4k_exp_w32_coal_pair(MatvecPairArgs p) {
    q4k_exp_w32_coal_body(blockIdx.z != 0 ? pair_second_args(p) : p.a0);
}

static __global__ void k_q4k_exp_l8_coal_pair(MatvecPairArgs p) {
    q4k_exp_l8_coal_body(blockIdx.z != 0 ? pair_second_args(p) : p.a0);
}

static __global__ void k_q6k_exp_smem_pair(MatvecPairArgs p) {
    q6k_exp_smem_body(blockIdx.z != 0 ? pair_second_args(p) : p.a0);
}

inline bool launch_exp_fast_pair(uint32_t type, const MatvecPairArgs& p, cudaStream_t st) {
    if (!p.a0.exp_ids) return false;
    const int nw = (p.a0.n_work > 0) ? p.a0.n_work : (p.a0.nb * p.a0.n_used);
    if (nw <= 0) return true;
    const int max_r = (p.a0.out_rows > p.out_rows1) ? p.a0.out_rows : p.out_rows1;
    if (type == 12 && is_q4k_aligned(p.a0) && is_q4k_aligned(pair_second_args(p))) {
        if (p.a0.k >= 1024) {
            k_q4k_exp_w32_coal_pair<<<dim3((max_r + 3) / 4, nw, 2), 128, 0, st>>>(p);
            return true;
        }
        if (p.a0.k >= 256) {
            k_q4k_exp_l8_coal_pair<<<dim3((max_r + 15) / 16, nw, 2), 128, 0, st>>>(p);
            return true;
        }
    }
    if (type == 14 && is_q6k_aligned(p.a0) && is_q6k_aligned(pair_second_args(p))) {
        k_q6k_exp_smem_pair<<<dim3((max_r + 3) / 4, nw, 2), 128, 0, st>>>(p);
        return true;
    }
    return false;
}

// The paired grids of two same-typed matvecs sharing the quantized input (xq/meta) or the FP32 input; false when none
// applies
inline bool launch_pair_typed(uint32_t type0, uint32_t type1, const MatvecPairArgs& p, cudaStream_t st) {
    if (type0 != type1) return false;
    if (q8_dense_fast_applies(type0, p.a0)) return launch_dense_fast_pair(type0, p, st);
    if (launch_exp_fast_pair(type0, p, st)) return true;
    if (type0 == 0) return launch_f32_pair(p, st);
    if ((p.a0.k % 32) != 0) return false;
    if (type0 == 12) return launch_q8_pair_typed<12>(p, st);
    if (type0 == 14) return launch_q8_pair_typed<14>(p, st);
    return type0 == 8 && launch_q8_pair_typed<8>(p, st);
}

// Launch two matvecs in a single grid when the types match and a paired kernel exists, else one after the other
inline void launch_matvec_pair(uint32_t type0, uint32_t type1, const MatvecPairArgs& p, cudaStream_t st) {
    const bool single = p.a0.exp_ids != nullptr && !expert_pair_enabled();
    if (!single && launch_pair_typed(type0, type1, p, st)) return;
    launch_matvec(type0, p.a0, st);
    launch_matvec(type1, pair_second_args(p), st);
}

}  // namespace tona::cuda::kern
