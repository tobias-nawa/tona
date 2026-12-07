// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// 1-launch Grouped Tensor-Core (mma.sync.aligned.m16n8k16, f16->f32) MoE prefill GEMMs for quantized VRAM experts.
// Eliminates per-expert host launches (2 launches/layer vs 2,300+) and global F16 weight/gather/scatter round-trips.
// Tile: BM = 32, BN = 64, BK = 256 (48 KiB static smem, 128 threads = 4 warps, 100 % coalesced 256-weight superblocks).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/flash_attn_tc.h"
#include "backends/cuda/kernels/moe_ops.h"
#include "backends/cuda/kernels/ops.h"

namespace tona::cuda::kern {

struct MoeTcTask {
    int32_t slot;
    int32_t offset;
    int32_t m0;
    int32_t cnt;
};

struct MoeTcGateUpArgs {
    const __half* xn_f16;
    const uint8_t* w_gate;
    const uint8_t* w_up;
    const int32_t* all_idx;
    const MoeTcTask* tasks;
    __half* act_f16;
    int64_t row_bytes_g;
    int64_t exp_bytes_g;
    int64_t row_bytes_u;
    int64_t exp_bytes_u;
    int d;
    int eff;
};

struct MoeTcDownArgs {
    const __half* act_f16;
    const uint8_t* w_down;
    const int32_t* all_idx;
    const float* all_w;
    const MoeTcTask* tasks;
    int64_t* moe_acc;
    int64_t row_bytes;
    int64_t exp_bytes;
    int d;
    int eff;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

template <uint32_t T>
__device__ __forceinline__ void moe_tc_dequant_tile(const uint8_t* w_exp, int64_t row_bytes, int n0, int sub_base,
                                                    __half* s_w) {
    // 64 rows x 8 sub-blocks (256 weights) = 512 sub-blocks across 128 threads -> 8 consecutive threads share 1
    // superblock.
    for (int sb = threadIdx.x; sb < 64 * 8; sb += 128) {
        const int r = sb >> 3;
        const int s8 = sb & 7;
        Dec32 dec{};
        decode_sub_q8<T>(w_exp + static_cast<int64_t>(n0 + r) * row_bytes, sub_base + s8, dec);
        const int col0 = s8 << 5;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float sc = (g < 2) ? dec.s_lo : dec.s_hi;
            const float bi = has_offset<T>() ? ((g < 2) ? dec.b_lo : dec.b_hi) : 0.0f;
            const uint32_t u0 = static_cast<uint32_t>(dec.w[2 * g]);
            const uint32_t u1 = static_cast<uint32_t>(dec.w[2 * g + 1]);
            auto deq = [&](uint32_t u, int sh) -> float {
                const float q = is_u8_weight<T>() ? static_cast<float>((u >> sh) & 0xFFu)
                                                  : static_cast<float>(static_cast<int8_t>((u >> sh) & 0xFFu));
                return fmaf(sc, q, bi);
            };
            uint4 v;
            v.x = tc_pack_h2(deq(u0, 0), deq(u0, 8));
            v.y = tc_pack_h2(deq(u0, 16), deq(u0, 24));
            v.z = tc_pack_h2(deq(u1, 0), deq(u1, 8));
            v.w = tc_pack_h2(deq(u1, 16), deq(u1, 24));
            *reinterpret_cast<uint4*>(&s_w[tc_swz(r, col0 + g * 8)]) = v;
        }
    }
}

__device__ __forceinline__ void moe_tc_load_a_gather(const __half* xn_f16, const int32_t* idx_base, int cnt, int k0,
                                                     int d, __half* s_a) {
    for (int idx = threadIdx.x; idx < 32 * 32; idx += 128) {
        const int r = idx >> 5;
        const int c8 = (idx & 31) << 3;
        uint4 v{0, 0, 0, 0};
        if (r < cnt) {
            const int tok = __ldg(&idx_base[r]);
            v = *reinterpret_cast<const uint4*>(xn_f16 + static_cast<int64_t>(tok) * d + k0 + c8);
        }
        *reinterpret_cast<uint4*>(&s_a[tc_swz(r, c8)]) = v;
    }
}

__device__ __forceinline__ void moe_tc_load_a_flat(const __half* act_f16, int row0, int cnt, int k0, int eff,
                                                   __half* s_a) {
    for (int idx = threadIdx.x; idx < 32 * 32; idx += 128) {
        const int r = idx >> 5;
        const int c8 = (idx & 31) << 3;
        uint4 v{0, 0, 0, 0};
        if (r < cnt) {
            v = *reinterpret_cast<const uint4*>(act_f16 + static_cast<int64_t>(row0 + r) * eff + k0 + c8);
        }
        *reinterpret_cast<uint4*>(&s_a[tc_swz(r, c8)]) = v;
    }
}

__device__ __forceinline__ void moe_tc_mma_256(const __half* s_a, const __half* s_w, int warp, int lane,
                                               float (&acc)[4][4]) {
    const int ar = (warp >> 1) * 16 + (lane & 15);
    const int ac = (lane >> 4) << 3;
    const int br0 = (warp & 1) * 32 + (lane & 7);
    const int bc = ((lane >> 3) & 1) << 3;
#pragma unroll
    for (int ks = 0; ks < 256; ks += 16) {
        uint32_t af[4];
        tc_ldm_x4(af, tc_smem_u32(&s_a[tc_swz(ar, ks + ac)]));
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            uint32_t bf[2];
            tc_ldm_x2(bf, tc_smem_u32(&s_w[tc_swz(br0 + nt * 8, ks + bc)]));
            tc_mma_m16n8k16(acc[nt], af, bf);
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

template <uint32_t TG, uint32_t TU>
static __global__ void __launch_bounds__(128) k_moe_tc_gate_up_silu(MoeTcGateUpArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const MoeTcTask tk = a.tasks[blockIdx.x];
    const int n0 = blockIdx.y * 64;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint8_t* wg_exp = a.w_gate + static_cast<int64_t>(tk.slot) * a.exp_bytes_g;
    const uint8_t* wu_exp = a.w_up + static_cast<int64_t>(tk.slot) * a.exp_bytes_u;
    const int32_t* idx_base = a.all_idx + tk.offset + tk.m0;

    __shared__ __half s_a[32 * 256];
    __shared__ __half s_w[64 * 256];
    float acc_g[4][4] = {};
    float acc_u[4][4] = {};

    for (int k0 = 0; k0 < a.d; k0 += 256) {
        moe_tc_load_a_gather(a.xn_f16, idx_base, tk.cnt, k0, a.d, s_a);
        moe_tc_dequant_tile<TG>(wg_exp, a.row_bytes_g, n0, k0 >> 5, s_w);
        __syncthreads();
        moe_tc_mma_256(s_a, s_w, warp, lane, acc_g);
        __syncthreads();
        moe_tc_dequant_tile<TU>(wu_exp, a.row_bytes_u, n0, k0 >> 5, s_w);
        __syncthreads();
        moe_tc_mma_256(s_a, s_w, warp, lane, acc_u);
        __syncthreads();
    }

    const int r0 = (warp >> 1) * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int c_off = n0 + (warp & 1) * 32 + (lane & 3) * 2;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int col = c_off + nt * 8;
        if (r0 < tk.cnt) {
            const __half2 h =
                __floats2half2_rn(op_silu(acc_g[nt][0]) * acc_u[nt][0], op_silu(acc_g[nt][1]) * acc_u[nt][1]);
            *reinterpret_cast<__half2*>(a.act_f16 + static_cast<int64_t>(tk.offset + tk.m0 + r0) * a.eff + col) = h;
        }
        if (r1 < tk.cnt) {
            const __half2 h =
                __floats2half2_rn(op_silu(acc_g[nt][2]) * acc_u[nt][2], op_silu(acc_g[nt][3]) * acc_u[nt][3]);
            *reinterpret_cast<__half2*>(a.act_f16 + static_cast<int64_t>(tk.offset + tk.m0 + r1) * a.eff + col) = h;
        }
    }
#else
    (void)a;
#endif
}

template <uint32_t TD>
static __global__ void __launch_bounds__(128) k_moe_tc_down_scatter(MoeTcDownArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const MoeTcTask tk = a.tasks[blockIdx.x];
    const int n0 = blockIdx.y * 64;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint8_t* wd_exp = a.w_down + static_cast<int64_t>(tk.slot) * a.exp_bytes;
    const int row0 = tk.offset + tk.m0;

    __shared__ __half s_a[32 * 256];
    __shared__ __half s_w[64 * 256];
    float acc[4][4] = {};

    for (int k0 = 0; k0 < a.eff; k0 += 256) {
        moe_tc_load_a_flat(a.act_f16, row0, tk.cnt, k0, a.eff, s_a);
        moe_tc_dequant_tile<TD>(wd_exp, a.row_bytes, n0, k0 >> 5, s_w);
        __syncthreads();
        moe_tc_mma_256(s_a, s_w, warp, lane, acc);
        __syncthreads();
    }

    const int r0 = (warp >> 1) * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int c_off = n0 + (warp & 1) * 32 + (lane & 3) * 2;
    if (r0 < tk.cnt) {
        const int tok = __ldg(&a.all_idx[row0 + r0]);
        const float w = __ldg(&a.all_w[row0 + r0]);
        auto* dst = reinterpret_cast<unsigned long long*>(a.moe_acc + static_cast<int64_t>(tok) * a.d);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = c_off + nt * 8;
            atomicAdd(dst + col, static_cast<unsigned long long>(det_to_fix(acc[nt][0] * w)));
            atomicAdd(dst + col + 1, static_cast<unsigned long long>(det_to_fix(acc[nt][1] * w)));
        }
    }
    if (r1 < tk.cnt) {
        const int tok = __ldg(&a.all_idx[row0 + r1]);
        const float w = __ldg(&a.all_w[row0 + r1]);
        auto* dst = reinterpret_cast<unsigned long long*>(a.moe_acc + static_cast<int64_t>(tok) * a.d);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = c_off + nt * 8;
            atomicAdd(dst + col, static_cast<unsigned long long>(det_to_fix(acc[nt][2] * w)));
            atomicAdd(dst + col + 1, static_cast<unsigned long long>(det_to_fix(acc[nt][3] * w)));
        }
    }
#else
    (void)a;
#endif
}

inline bool launch_moe_tc_gate_up(uint32_t tg, uint32_t tu, int n_tasks, const MoeTcGateUpArgs& a, cudaStream_t st) {
    if (n_tasks <= 0 || (a.d % 256) != 0 || (a.eff % 64) != 0) return false;
#if defined(__CUDACC__)
    const dim3 grid(n_tasks, a.eff / 64);
    if (tg == 12 && tu == 12) {
        k_moe_tc_gate_up_silu<12, 12><<<grid, 128, 0, st>>>(a);
        return true;
    }
    if (tg == 14 && tu == 14) {
        k_moe_tc_gate_up_silu<14, 14><<<grid, 128, 0, st>>>(a);
        return true;
    }
    if (tg == 8 && tu == 8) {
        k_moe_tc_gate_up_silu<8, 8><<<grid, 128, 0, st>>>(a);
        return true;
    }
#endif
    return false;
}

inline bool launch_moe_tc_down(uint32_t td, int n_tasks, const MoeTcDownArgs& a, cudaStream_t st) {
    if (n_tasks <= 0 || (a.eff % 256) != 0 || (a.d % 64) != 0) return false;
#if defined(__CUDACC__)
    const dim3 grid(n_tasks, a.d / 64);
    if (td == 12) {
        k_moe_tc_down_scatter<12><<<grid, 128, 0, st>>>(a);
        return true;
    }
    if (td == 14) {
        k_moe_tc_down_scatter<14><<<grid, 128, 0, st>>>(a);
        return true;
    }
    if (td == 8) {
        k_moe_tc_down_scatter<8><<<grid, 128, 0, st>>>(a);
        return true;
    }
#endif
    return false;
}

}  // namespace tona::cuda::kern
