// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Tensor-Core FlashAttention-2 (mma.sync.aligned.m16n8k16) for plain GQA with HD = 128 (24 KiB smem, 4 blocks/SM;
// F16 caches use the cp.async kernel below, int8 caches the synchronous one).
// Architecture-agnostic pure math (no ArchId or model headers); included by kernels/nh_ops.h.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/flash_attn_tc.h"

namespace tona::cuda::kern {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ int tc_swz128(int row, int col_half) { return (row << 7) | (col_half ^ ((row & 7) << 3)); }

__device__ __forceinline__ void tc_load_q_128(const AttnPrefillArgs& a, int q_base, int qh, __half* s_q) {
    constexpr float kScaleLog2 = 0.08838834764831845f * 1.4426950408889634f;  // 1/sqrt(128) * log2(e)
    for (int idx = threadIdx.x; idx < 64 * 16; idx += 128) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        uint4 v{0, 0, 0, 0};
        const int qi = q_base + r;
        if (qi < a.n_tok) {
            const float* qp = a.q + (static_cast<int64_t>(qi) * a.n_head + qh) * 128 + c8;
            const float4 f0 = reinterpret_cast<const float4*>(qp)[0];
            const float4 f1 = reinterpret_cast<const float4*>(qp)[1];
            v.x = tc_pack_h2(f0.x * kScaleLog2, f0.y * kScaleLog2);
            v.y = tc_pack_h2(f0.z * kScaleLog2, f0.w * kScaleLog2);
            v.z = tc_pack_h2(f1.x * kScaleLog2, f1.y * kScaleLog2);
            v.w = tc_pack_h2(f1.z * kScaleLog2, f1.w * kScaleLog2);
        }
        *reinterpret_cast<uint4*>(&s_q[tc_swz128(r, c8)]) = v;
    }
}

__device__ __forceinline__ void tc_load_kv_128(const KvRef& kv, bool is_v, int kv_base, int cnt, int kvh,
                                               __half* s_kv) {
    for (int idx = threadIdx.x; idx < 32 * 16; idx += 128) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        uint4 v{0, 0, 0, 0};
        if (r < cnt) v = kv.load8(is_v, kv_base + r, kvh, c8);
        *reinterpret_cast<uint4*>(&s_kv[tc_swz128(r, c8)]) = v;
    }
}

__device__ __forceinline__ void tc_softmax_pack_128(const float (&s)[4][4], float (&m_max)[2], float (&l_sum)[2],
                                                    float (&o)[16][4], uint32_t (&p_frag)[2][4]) {
    float mt0 = -INFINITY;
    float mt1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        mt0 = fmaxf(mt0, fmaxf(s[nt][0], s[nt][1]));
        mt1 = fmaxf(mt1, fmaxf(s[nt][2], s[nt][3]));
    }
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));
    const bool ok0 = (mt0 > -INFINITY);
    const bool ok1 = (mt1 > -INFINITY);
    if (ok0) {
        const float nm0 = fmaxf(m_max[0], mt0);
        const float al0 = (m_max[0] == -INFINITY) ? 0.0f : exp2f(m_max[0] - nm0);
        m_max[0] = nm0;
        l_sum[0] *= al0;
        if (al0 != 1.0f) {
#pragma unroll
            for (int d = 0; d < 16; ++d) o[d][0] *= al0, o[d][1] *= al0;
        }
    }
    if (ok1) {
        const float nm1 = fmaxf(m_max[1], mt1);
        const float al1 = (m_max[1] == -INFINITY) ? 0.0f : exp2f(m_max[1] - nm1);
        m_max[1] = nm1;
        l_sum[1] *= al1;
        if (al1 != 1.0f) {
#pragma unroll
            for (int d = 0; d < 16; ++d) o[d][2] *= al1, o[d][3] *= al1;
        }
    }
    float ps0 = 0.0f;
    float ps1 = 0.0f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const float p0 = ok0 ? exp2f(s[nt][0] - m_max[0]) : 0.0f;
        const float p1 = ok0 ? exp2f(s[nt][1] - m_max[0]) : 0.0f;
        const float p2 = ok1 ? exp2f(s[nt][2] - m_max[1]) : 0.0f;
        const float p3 = ok1 ? exp2f(s[nt][3] - m_max[1]) : 0.0f;
        ps0 += p0 + p1;
        ps1 += p2 + p3;
        p_frag[nt >> 1][(nt & 1) << 1] = tc_pack_h2(p0, p1);
        p_frag[nt >> 1][((nt & 1) << 1) + 1] = tc_pack_h2(p2, p3);
    }
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1);
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
    l_sum[0] += ps0;
    l_sum[1] += ps1;
}

__device__ __forceinline__ void tc_qk_gemm_128(const __half* s_q, const __half* s_k, int warp, int lane,
                                               float (&s)[4][4]) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
    const int ar = warp * 16 + (lane & 15);
    const int ac_off = (lane >> 4) << 3;
    const int br_off = lane & 7;
    const int bc_off = ((lane >> 3) & 1) << 3;
#pragma unroll
    for (int k = 0; k < 128; k += 16) {
        uint32_t af[4];
        tc_ldm_x4(af, tc_smem_u32(&s_q[tc_swz128(ar, k + ac_off)]));
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            uint32_t bf[2];
            tc_ldm_x2(bf, tc_smem_u32(&s_k[tc_swz128(nt * 8 + br_off, k + bc_off)]));
            tc_mma_m16n8k16(s[nt], af, bf);
        }
    }
}

__device__ __forceinline__ void tc_pv_gemm_128(const uint32_t (&p_frag)[2][4], const __half* s_v, int lane,
                                               float (&o)[16][4]) {
    const int vr_off = lane & 15;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            uint32_t bf[2];
            tc_ldm_x2_trans(bf, tc_smem_u32(&s_v[tc_swz128(kt * 16 + vr_off, dt * 8)]));
            tc_mma_m16n8k16(o[dt], p_frag[kt], bf);
        }
    }
}

__device__ __forceinline__ void tc_store_out_128(const AttnPrefillArgs& a, int q_base, int qh, int row0, int tid,
                                                 const float (&l_sum)[2], const float (&o)[16][4]) {
    const float inv0 = (l_sum[0] > 0.0f) ? (1.0f / l_sum[0]) : 0.0f;
    const float inv1 = (l_sum[1] > 0.0f) ? (1.0f / l_sum[1]) : 0.0f;
    const int r0 = q_base + row0;
    const int r1 = r0 + 8;
    float* op0 = (r0 < a.n_tok) ? (a.out + (static_cast<int64_t>(r0) * a.n_head + qh) * 128) : nullptr;
    float* op1 = (r1 < a.n_tok) ? (a.out + (static_cast<int64_t>(r1) * a.n_head + qh) * 128) : nullptr;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int c = dt * 8 + tid * 2;
        if (op0) op0[c] = o[dt][0] * inv0, op0[c + 1] = o[dt][1] * inv0;
        if (op1) op1[c] = o[dt][2] * inv1, op1[c + 1] = o[dt][3] * inv1;
    }
}

// Tensor-Core FlashAttention-2 (mma.sync.aligned.m16n8k16) for HD = 128 (24 KiB smem -> 4 blocks/SM on sm_120).
static __global__ void __launch_bounds__(128, 4) k_gqa_prefill_tc_128(AttnPrefillArgs a) {
    const int qh = blockIdx.x;
    const int q_base = blockIdx.y * 64;
    if (qh >= a.n_head || q_base >= a.n_tok) return;
    const int kvh = qh / (a.n_head / a.n_kv);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    __shared__ __half s_q[64 * 128];
    __shared__ __half s_kv[32 * 128];
    tc_load_q_128(a, q_base, qh, s_q);
    float o[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.0f;
    float m_max[2] = {-INFINITY, -INFINITY};
    float l_sum[2] = {0.0f, 0.0f};
    const int kv_end = a.pos0 + min(a.n_tok, q_base + 64);
    const int full_end = a.pos0 + q_base;
    const int qpos0 = a.pos0 + q_base + warp * 16 + gid;
    const KvRef kvr = kv_ref_of(a, a.n_kv, 128);
    for (int kv_base = 0; kv_base < kv_end; kv_base += 32) {
        const int cnt = min(32, kv_end - kv_base);
        tc_load_kv_128(kvr, false, kv_base, cnt, kvh, s_kv);
        __syncthreads();
        float s[4][4];
        tc_qk_gemm_128(s_q, s_kv, warp, lane, s);
        __syncthreads();
        tc_load_kv_128(kvr, true, kv_base, cnt, kvh, s_kv);
        if (kv_base + 31 > full_end) tc_apply_causal(s, qpos0, kv_base, tid);
        uint32_t p_frag[2][4];
        tc_softmax_pack_128(s, m_max, l_sum, o, p_frag);
        __syncthreads();
        tc_pv_gemm_128(p_frag, s_kv, lane, o);
        __syncthreads();
    }
    tc_store_out_128(a, q_base, qh, warp * 16 + gid, tid, l_sum, o);
}

// F16 K/V tiles land in the swizzled shared layout by 16-byte cp.async, one tile ahead of the products (see the int8
// kernel in flash_attn_tc.h). K and V each have one 8 KiB buffer: the next K loads during softmax and PV, the next V
// during the following QK. Q sits in registers, so shared memory is 16 KiB per block. Three blocks per SM: the
// register file (64 K registers per SM, CUDA programming guide, compute capability 12.x) allows 65536 / (3 x 128
// threads) = 170 registers per thread, where four blocks (128) would spill.
__device__ __forceinline__ void tc_issue_kv_128(const KvRef& kv, bool is_v, int kv_base, int cnt, int kvh,
                                                __half* dst) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = threadIdx.x + i * 128;
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        const bool ok = r < cnt;
        const __half* src = kv.f16(is_v, kv_base + (ok ? r : 0)) + static_cast<int64_t>(kvh) * 128 + c8;
        cp16(&dst[tc_swz128(r, c8)], src, ok);
    }
}

static __global__ void __launch_bounds__(128, 3) k_gqa_prefill_tc_128_f16(AttnPrefillArgs a) {
    const int qh = blockIdx.x;
    const int q_base = blockIdx.y * 64;
    if (qh >= a.n_head || q_base >= a.n_tok) return;
    const int kvh = qh / (a.n_head / a.n_kv);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    __shared__ __align__(16) __half sm[64 * 128];  // Q at the start, then the K and V buffers
    __half* kb = sm;
    __half* vb = sm + 32 * 128;
    tc_load_q_128(a, q_base, qh, sm);
    __syncthreads();
    uint32_t qf[8][4];
    const int ar = warp * 16 + (lane & 15);
    const int ac_off = (lane >> 4) << 3;
#pragma unroll
    for (int k = 0; k < 8; ++k) tc_ldm_x4(qf[k], tc_smem_u32(&sm[tc_swz128(ar, k * 16 + ac_off)]));
    __syncthreads();
    float o[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.0f;
    float m_max[2] = {-INFINITY, -INFINITY};
    float l_sum[2] = {0.0f, 0.0f};
    const int kv_end = a.pos0 + min(a.n_tok, q_base + 64);
    const int full_end = a.pos0 + q_base;
    const int qpos0 = a.pos0 + q_base + warp * 16 + gid;
    const KvRef kvr = kv_ref_of(a, a.n_kv, 128);
    tc_issue_kv_128(kvr, false, 0, min(32, kv_end), kvh, kb);
    cp_commit();
    tc_issue_kv_128(kvr, true, 0, min(32, kv_end), kvh, vb);
    cp_commit();
    const int br_off = lane & 7;
    const int bc_off = ((lane >> 3) & 1) << 3;
    for (int kv_base = 0; kv_base < kv_end; kv_base += 32) {
        const int nxt = kv_base + 32;
        const int ncnt = min(32, kv_end - nxt);
        cp_wait<1>();  // K of this tile; V may still be in flight
        __syncthreads();
        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t bf[2];
                tc_ldm_x2(bf, tc_smem_u32(&kb[tc_swz128(nt * 8 + br_off, k * 16 + bc_off)]));
                tc_mma_m16n8k16(s[nt], qf[k], bf);
            }
        }
        __syncthreads();
        if (nxt < kv_end) tc_issue_kv_128(kvr, false, nxt, ncnt, kvh, kb);
        cp_commit();
        cp_wait<1>();  // V of this tile; the next K may still be in flight
        __syncthreads();
        if (kv_base + 31 > full_end) tc_apply_causal(s, qpos0, kv_base, tid);
        uint32_t p_frag[2][4];
        tc_softmax_pack_128(s, m_max, l_sum, o, p_frag);
        tc_pv_gemm_128(p_frag, vb, lane, o);
        __syncthreads();
        if (nxt < kv_end) tc_issue_kv_128(kvr, true, nxt, ncnt, kvh, vb);
        cp_commit();
    }
    tc_store_out_128(a, q_base, qh, warp * 16 + gid, tid, l_sum, o);
}

#else

static __global__ void k_gqa_prefill_tc_128(AttnPrefillArgs) {}

static __global__ void k_gqa_prefill_tc_128_f16(AttnPrefillArgs) {}

#endif

inline void launch_gqa_prefill_tc_128(const AttnPrefillArgs& a, cudaStream_t st) {
    dim3 grid(a.n_head, (a.n_tok + 63) / 64);
    if (a.kv_row8 == 0)
        k_gqa_prefill_tc_128_f16<<<grid, 128, 0, st>>>(a);
    else
        k_gqa_prefill_tc_128<<<grid, 128, 0, st>>>(a);
}

}  // namespace tona::cuda::kern
