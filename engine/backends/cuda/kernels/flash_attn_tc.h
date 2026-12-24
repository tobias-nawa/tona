// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Tensor-Core FlashAttention-2 prefill kernel (mma.sync.aligned.m16n8k16, f16->f32) for HD = 256.
// Uses 48 KiB static shared memory (2 blocks/SM on sm_120) with 16-byte XOR swizzle for zero bank conflicts,
// direct register-to-register P->FP16 packing, causal tile skipping, and branchless interior tiles.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/prefill_ops.h"

namespace tona::cuda::kern {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ uint32_t tc_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ int tc_swz(int row, int col_half) { return (row << 8) | (col_half ^ ((row & 7) << 3)); }

__device__ __forceinline__ uint32_t tc_pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ void tc_ldm_x4(uint32_t (&a)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
}

__device__ __forceinline__ void tc_ldm_x2(uint32_t (&b)[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(b[0]), "=r"(b[1]) : "r"(addr));
}

__device__ __forceinline__ void tc_ldm_x2_trans(uint32_t (&b)[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(b[0]), "=r"(b[1])
                 : "r"(addr));
}

__device__ __forceinline__ void tc_mma_m16n8k16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void tc_load_q_tile(const AttnPrefillArgs& a, int q_base, int qh, __half* s_q) {
    // Bake 1/sqrt(256) * log2(e) into FP16 Q so online softmax uses fast exp2f directly.
    constexpr float kScaleLog2 = 0.0625f * 1.4426950408889634f;
    for (int idx = threadIdx.x; idx < 64 * 32; idx += 128) {
        const int r = idx >> 5;
        const int c8 = (idx & 31) << 3;
        uint4 v{0, 0, 0, 0};
        const int qi = q_base + r;
        if (qi < a.n_tok) {
            const float* qp = a.q + (static_cast<int64_t>(qi) * a.n_head + qh) * 256 + c8;
            const float4 f0 = reinterpret_cast<const float4*>(qp)[0];
            const float4 f1 = reinterpret_cast<const float4*>(qp)[1];
            v.x = tc_pack_h2(f0.x * kScaleLog2, f0.y * kScaleLog2);
            v.y = tc_pack_h2(f0.z * kScaleLog2, f0.w * kScaleLog2);
            v.z = tc_pack_h2(f1.x * kScaleLog2, f1.y * kScaleLog2);
            v.w = tc_pack_h2(f1.z * kScaleLog2, f1.w * kScaleLog2);
        }
        *reinterpret_cast<uint4*>(&s_q[tc_swz(r, c8)]) = v;
    }
}

__device__ __forceinline__ void tc_load_kv_tile(const KvRef& kv, bool is_v, int kv_base, int cnt, int kvh,
                                                __half* s_kv) {
    for (int idx = threadIdx.x; idx < 32 * 32; idx += 128) {
        const int r = idx >> 5;
        const int c8 = (idx & 31) << 3;
        uint4 v{0, 0, 0, 0};
        if (r < cnt) v = kv.load8(is_v, kv_base + r, kvh, c8);
        *reinterpret_cast<uint4*>(&s_kv[tc_swz(r, c8)]) = v;
    }
}

__device__ __forceinline__ void tc_qk_gemm(const __half* s_q, const __half* s_k, int warp, int lane, float (&s)[4][4]) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        s[nt][0] = 0.0f;
        s[nt][1] = 0.0f;
        s[nt][2] = 0.0f;
        s[nt][3] = 0.0f;
    }
    const int ar = warp * 16 + (lane & 15);
    const int ac_off = (lane >> 4) << 3;
    const int br_off = lane & 7;
    const int bc_off = ((lane >> 3) & 1) << 3;
#pragma unroll
    for (int k = 0; k < 256; k += 16) {
        uint32_t af[4];
        tc_ldm_x4(af, tc_smem_u32(&s_q[tc_swz(ar, k + ac_off)]));
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            uint32_t bf[2];
            tc_ldm_x2(bf, tc_smem_u32(&s_k[tc_swz(nt * 8 + br_off, k + bc_off)]));
            tc_mma_m16n8k16(s[nt], af, bf);
        }
    }
}

__device__ __forceinline__ void tc_apply_causal(float (&s)[4][4], int qpos0, int kv_base, int tid) {
    const int qpos1 = qpos0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int c0 = kv_base + nt * 8 + tid * 2;
        if (c0 > qpos0) s[nt][0] = -INFINITY;
        if (c0 + 1 > qpos0) s[nt][1] = -INFINITY;
        if (c0 > qpos1) s[nt][2] = -INFINITY;
        if (c0 + 1 > qpos1) s[nt][3] = -INFINITY;
    }
}

__device__ __forceinline__ void tc_softmax_pack(const float (&s)[4][4], float (&m_max)[2], float (&l_sum)[2],
                                                float (&o)[32][4], uint32_t (&p_frag)[2][4]) {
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
            for (int d = 0; d < 32; ++d) {
                o[d][0] *= al0;
                o[d][1] *= al0;
            }
        }
    }
    if (ok1) {
        const float nm1 = fmaxf(m_max[1], mt1);
        const float al1 = (m_max[1] == -INFINITY) ? 0.0f : exp2f(m_max[1] - nm1);
        m_max[1] = nm1;
        l_sum[1] *= al1;
        if (al1 != 1.0f) {
#pragma unroll
            for (int d = 0; d < 32; ++d) {
                o[d][2] *= al1;
                o[d][3] *= al1;
            }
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
        const int kt = nt >> 1;
        const int hi = (nt & 1) << 1;
        p_frag[kt][hi] = tc_pack_h2(p0, p1);
        p_frag[kt][hi + 1] = tc_pack_h2(p2, p3);
    }
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1);
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
    l_sum[0] += ps0;
    l_sum[1] += ps1;
}

__device__ __forceinline__ void tc_pv_gemm(const uint32_t (&p_frag)[2][4], const __half* s_v, int lane,
                                           float (&o)[32][4]) {
    const int vr_off = lane & 15;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        const int vr = kt * 16 + vr_off;
#pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            uint32_t bf[2];
            tc_ldm_x2_trans(bf, tc_smem_u32(&s_v[tc_swz(vr, dt * 8)]));
            tc_mma_m16n8k16(o[dt], p_frag[kt], bf);
        }
    }
}

__device__ __forceinline__ void tc_store_out(const AttnPrefillArgs& a, int q_base, int qh, int row0, int tid,
                                             const float (&l_sum)[2], const float (&o)[32][4]) {
    const float inv0 = (l_sum[0] > 0.0f) ? (1.0f / l_sum[0]) : 0.0f;
    const float inv1 = (l_sum[1] > 0.0f) ? (1.0f / l_sum[1]) : 0.0f;
    const int r0 = q_base + row0;
    const int r1 = r0 + 8;
    float* op0 = (r0 < a.n_tok) ? (a.out + (static_cast<int64_t>(r0) * a.n_head + qh) * 256) : nullptr;
    float* op1 = (r1 < a.n_tok) ? (a.out + (static_cast<int64_t>(r1) * a.n_head + qh) * 256) : nullptr;
#pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        const int c = dt * 8 + tid * 2;
        if (op0) {
            op0[c] = o[dt][0] * inv0;
            op0[c + 1] = o[dt][1] * inv0;
        }
        if (op1) {
            op1[c] = o[dt][2] * inv1;
            op1[c + 1] = o[dt][3] * inv1;
        }
    }
}

// Grid: (n_head, ceil(n_tok / 64)), blockDim: 128 (4 warps). 48 KiB static shared memory -> 2 blocks/SM on sm_120.
static __global__ void __launch_bounds__(128, 2) k_gqa_prefill_tc_256(AttnPrefillArgs a) {
    const int qh = blockIdx.x;
    const int q_base = blockIdx.y * 64;
    if (qh >= a.n_head || q_base >= a.n_tok) return;
    const int kvh = qh / (a.n_head / a.n_kv);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    __shared__ __half s_q[64 * 256];
    __shared__ __half s_kv[32 * 256];
    tc_load_q_tile(a, q_base, qh, s_q);

    float o[32][4];
#pragma unroll
    for (int d = 0; d < 32; ++d) {
        o[d][0] = 0.0f;
        o[d][1] = 0.0f;
        o[d][2] = 0.0f;
        o[d][3] = 0.0f;
    }
    float m_max[2] = {-INFINITY, -INFINITY};
    float l_sum[2] = {0.0f, 0.0f};

    const int q_end = min(a.n_tok, q_base + 64);
    const int kv_end = a.pos0 + q_end;
    const int full_end = a.pos0 + q_base;
    const int qpos0 = a.pos0 + q_base + warp * 16 + gid;

    const KvRef kvr = kv_ref_of(a, a.n_kv, 256);
    for (int kv_base = 0; kv_base < kv_end; kv_base += 32) {
        const int cnt = min(32, kv_end - kv_base);
        tc_load_kv_tile(kvr, false, kv_base, cnt, kvh, s_kv);
        __syncthreads();
        float s[4][4];
        tc_qk_gemm(s_q, s_kv, warp, lane, s);
        __syncthreads();
        tc_load_kv_tile(kvr, true, kv_base, cnt, kvh, s_kv);
        if (kv_base + 31 > full_end) tc_apply_causal(s, qpos0, kv_base, tid);
        uint32_t p_frag[2][4];
        tc_softmax_pack(s, m_max, l_sum, o, p_frag);
        __syncthreads();
        tc_pv_gemm(p_frag, s_kv, lane, o);
        __syncthreads();
    }
    tc_store_out(a, q_base, qh, warp * 16 + gid, tid, l_sum, o);
}

// int8 KV path. Raw int8 rows and their scales go global -> shared by cp.async (sizes 4, 8 or 16 B; only 16 B
// bypasses L1), one tile ahead of the products, so the load latency hides behind the other tile's math. Dequantization
// runs on the shared copy with the arithmetic of KvRef::load8, so results match the synchronous kernel bit for bit.
// Q lives in registers (64 x 256 half is 32 KiB per block that the staging buffers take over). Shared memory per
// block: K raw 8 KiB + K scales 1 KiB, V raw 8 KiB + V scales 1 KiB, and the 16 KiB half tile that also holds Q at
// the start: 34 KiB.
__device__ __forceinline__ void cp16(void* dst, const void* src, bool pred) {
    const uint32_t d = tc_smem_u32(dst);
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

struct TcRawTile {
    uint8_t* raw;  // 32 rows of 256 int8
    uint8_t* scl;  // 32 rows of 8 f32 scales
};

// One tile of raw int8 K or V of one head (32 rows of 256 B) and its scales (32 rows of 32 B)
__device__ __forceinline__ void as_issue(const KvRef& kv, bool is_v, int kv_base, int cnt, int kvh,
                                         const TcRawTile& dst) {
    const int64_t voff = tona::kv8::vec_offset(256, kvh, is_v);
    const int64_t soff = tona::kv8::scale_offset(kv.n_kv, 256, kvh, is_v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = threadIdx.x + i * 128;
        const int r = idx >> 4;
        const int ch = idx & 15;
        const bool ok = r < cnt;
        cp16(dst.raw + r * 256 + ch * 16, kv.row(kv_base + (ok ? r : 0)) + voff + ch * 16, ok);
    }
    if (threadIdx.x < 64) {
        const int r = threadIdx.x >> 1;
        const int ch = threadIdx.x & 1;
        const bool ok = r < cnt;
        cp16(dst.scl + r * 32 + ch * 16, kv.row(kv_base + (ok ? r : 0)) + soff + ch * 16, ok);
    }
}

// Raw smem tile to half in the swizzled tile; the arithmetic of KvRef::load8
__device__ __forceinline__ void as_dequant(const TcRawTile& t, __half* s_kv) {
    for (int idx = threadIdx.x; idx < 32 * 32; idx += 128) {
        const int r = idx >> 5;
        const int c8 = (idx & 31) << 3;
        const uint2 w = *reinterpret_cast<const uint2*>(t.raw + r * 256 + c8);
        const float scale = reinterpret_cast<const float*>(t.scl)[r * 8 + (c8 >> 5)];
        uint4 out;
        auto* o = reinterpret_cast<__half2*>(&out);
        const auto* q = reinterpret_cast<const int8_t*>(&w);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            o[j] =
                __floats2half2_rn(tona::kv8::dequantize(q[2 * j], scale), tona::kv8::dequantize(q[2 * j + 1], scale));
        *reinterpret_cast<uint4*>(&s_kv[tc_swz(r, c8)]) = out;
    }
}

static __global__ void __launch_bounds__(128, 2) k_gqa_prefill_tc_256_i8(AttnPrefillArgs a) {
    const int qh = blockIdx.x;
    const int q_base = blockIdx.y * 64;
    if (qh >= a.n_head || q_base >= a.n_tok) return;
    const int kvh = qh / (a.n_head / a.n_kv);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    __shared__ __align__(16) uint8_t sm[34816];
    __half* s_q = reinterpret_cast<__half*>(sm);  // only until the fragments are in registers
    __half* s_kv = reinterpret_cast<__half*>(sm);
    const TcRawTile k_tile{sm + 16384, sm + 24576};
    const TcRawTile v_tile{sm + 25600, sm + 33792};
    tc_load_q_tile(a, q_base, qh, s_q);
    __syncthreads();
    uint32_t qf[16][4];
    {
        const int ar = warp * 16 + (lane & 15);
        const int ac_off = (lane >> 4) << 3;
#pragma unroll
        for (int k = 0; k < 16; ++k) tc_ldm_x4(qf[k], tc_smem_u32(&s_q[tc_swz(ar, k * 16 + ac_off)]));
    }
    __syncthreads();

    float o[32][4];
#pragma unroll
    for (int d = 0; d < 32; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.0f;
    float m_max[2] = {-INFINITY, -INFINITY};
    float l_sum[2] = {0.0f, 0.0f};
    const int q_end = min(a.n_tok, q_base + 64);
    const int kv_end = a.pos0 + q_end;
    const int full_end = a.pos0 + q_base;
    const int qpos0 = a.pos0 + q_base + warp * 16 + gid;
    const KvRef kvr = kv_ref_of(a, a.n_kv, 256);

    as_issue(kvr, false, 0, min(32, kv_end), kvh, k_tile);
    cp_commit();
    as_issue(kvr, true, 0, min(32, kv_end), kvh, v_tile);
    cp_commit();
    const int br_off = lane & 7;
    const int bc_off = ((lane >> 3) & 1) << 3;
    for (int kv_base = 0; kv_base < kv_end; kv_base += 32) {
        const int cnt = min(32, kv_end - kv_base);
        const int nxt = kv_base + 32;
        const int ncnt = min(32, kv_end - nxt);
        cp_wait<1>();  // K of this tile (V may still be in flight)
        __syncthreads();
        as_dequant(k_tile, s_kv);
        __syncthreads();
        if (nxt < kv_end) as_issue(kvr, false, nxt, ncnt, kvh, k_tile);
        cp_commit();
        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t bf[2];
                tc_ldm_x2(bf, tc_smem_u32(&s_kv[tc_swz(nt * 8 + br_off, k * 16 + bc_off)]));
                tc_mma_m16n8k16(s[nt], qf[k], bf);
            }
        }
        cp_wait<1>();  // V of this tile (the K of the next may still be in flight)
        __syncthreads();
        as_dequant(v_tile, s_kv);
        if (kv_base + 31 > full_end) tc_apply_causal(s, qpos0, kv_base, tid);
        uint32_t p_frag[2][4];
        tc_softmax_pack(s, m_max, l_sum, o, p_frag);
        __syncthreads();
        if (nxt < kv_end) as_issue(kvr, true, nxt, ncnt, kvh, v_tile);
        cp_commit();
        tc_pv_gemm(p_frag, s_kv, lane, o);
    }
    tc_store_out(a, q_base, qh, warp * 16 + gid, tid, l_sum, o);
}

#else

static __global__ void k_gqa_prefill_tc_256(AttnPrefillArgs) {}

static __global__ void k_gqa_prefill_tc_256_i8(AttnPrefillArgs) {}

#endif

inline void launch_gqa_prefill_tc_256(const AttnPrefillArgs& a, cudaStream_t st) {
    dim3 grid(a.n_head, (a.n_tok + 63) / 64);
    if (a.kv_row8 != 0)
        k_gqa_prefill_tc_256_i8<<<grid, 128, 0, st>>>(a);
    else
        k_gqa_prefill_tc_256<<<grid, 128, 0, st>>>(a);
}

}  // namespace tona::cuda::kern
