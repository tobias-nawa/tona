// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Q8_0 x Q8_0 matrix product on the int8 tensor cores: out[m][n] (+)= sum over blocks of 32 of
// fma(float(int dot), scale_a[m] * scale_w[n], sum). Same arithmetic and block order as matmul_q8 (q8.h), so the result
// equals the CPU reference bit for bit. Activations a [M_pad][K] and weights w [N][K] are int8 with one F32 scale per
// block of 32 along K; M_pad is a multiple of 128 (rows >= M are read, never written), N a multiple of 128 (64 with
// swiglu), K of 64.
// Tile 128 x 128 per block of 8 warps (each 64 x 32), two stages of cp.async over K tiles of 64.
#pragma once

#include "backends/cuda/models/qwen3_embed/util.h"

namespace tona::qwen3_embed::cu {

// Two stages of 22.5 KB: two blocks per SM (the exchange of the swiglu epilogue needs 32 KB of the stages)
constexpr int kBM = 128, kBN = 128, kBKB = 2, kBK = kBKB * 32, kSRow = kBK + 16, kStages = 2, kGemmThreads = 256;

struct GemmArgs {
    const int8_t *aq, *wq;
    const float *ad, *wd;
    float* out;
    int M, N, K;
    int accumulate;
    // swiglu: the block computes 64 columns of this product (rows of wq, wd: the gate) and the same 64 of the up
    // product (wq2, wd2) and writes silu(gate) * up quantized to Q8_0 rows (oq, od; N is the width of both) instead of
    // out
    int swiglu = 0;
    const int8_t* wq2 = nullptr;
    const float* wd2 = nullptr;
    int8_t* oq = nullptr;
    float* od = nullptr;
    __half* out16 = nullptr;  // when set, the result goes here as FP16 (no accumulate) instead of into out
    int ad_ld =
        0;  // rows between two k blocks of the scales ad and od (block-major); the scales wd, wd2 are N rows apart
};

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void mma_s8(int* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Scales are stored [k block][row] so a thread reads the two columns of its fragment with one 8-byte load and a tile
// arrives with 16-byte copies
struct GemmSmem {
    int8_t a[kStages][kBM][kSRow], w[kStages][kBN][kSRow];
    float ad[kStages][kBKB][kBM], wd[kStages][kBKB][kBN];
};

// Copies the K tile kt of the block's 128 rows of A and W into stage st
__device__ __forceinline__ void gemm_load(GemmSmem& s, const GemmArgs& g, int m0, int n0, int kt, int st) {
    const int tid = threadIdx.x;
    constexpr int kCh = kBK / 16;  // 16-byte chunks per row
#pragma unroll
    for (int i = 0; i < kBM * kCh / kGemmThreads; i++) {
        const int c = tid + i * kGemmThreads, row = c / kCh, col = (c % kCh) * 16;
        cp_async16(&s.a[st][row][col], g.aq + (size_t)(m0 + row) * g.K + kt * kBK + col);
        const int wr = n0 + (g.swiglu ? row & 63 : row);
        cp_async16(&s.w[st][row][col], (g.swiglu && row >= 64 ? g.wq2 : g.wq) + (size_t)wr * g.K + kt * kBK + col);
    }
    // Scales are block-major in global memory ([k block][row], ad_ld rows apart): 128 consecutive rows are 32 chunks of
    // 16 bytes
    if (tid < 2 * kBKB * 32) {
        const int kb = (tid & (kBKB * 32 - 1)) >> 5, ch = tid & 31, r = ch * 4, blk = kt * kBKB + kb;
        if (tid < kBKB * 32) {
            cp_async16(&s.ad[st][kb][r], g.ad + (size_t)blk * g.ad_ld + m0 + r);
        } else {
            const bool up = g.swiglu && r >= 64;
            cp_async16(&s.wd[st][kb][r], (up ? g.wd2 : g.wd) + (size_t)blk * g.N + n0 + (g.swiglu ? r & 63 : r));
        }
    }
}

// One block of 32 along K for the warp's 64 x 32 tile
__device__ __forceinline__ void gemm_block(const GemmSmem& s, int st, int kb, int wm, int wn, float (&acc)[4][4][4]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    uint32_t af[4][4], bf[4][2];
    float sa[4][2];
#pragma unroll
    for (int mi = 0; mi < 4; mi++) {
        const int r = wm * 64 + mi * 16 + g;
        af[mi][0] = *(const uint32_t*)&s.a[st][r][kb * 32 + 4 * t];
        af[mi][1] = *(const uint32_t*)&s.a[st][r + 8][kb * 32 + 4 * t];
        af[mi][2] = *(const uint32_t*)&s.a[st][r][kb * 32 + 16 + 4 * t];
        af[mi][3] = *(const uint32_t*)&s.a[st][r + 8][kb * 32 + 16 + 4 * t];
        sa[mi][0] = s.ad[st][kb][r], sa[mi][1] = s.ad[st][kb][r + 8];
    }
#pragma unroll
    for (int ni = 0; ni < 4; ni++) {
        const int c = wn * 32 + ni * 8 + g;
        bf[ni][0] = *(const uint32_t*)&s.w[st][c][kb * 32 + 4 * t];
        bf[ni][1] = *(const uint32_t*)&s.w[st][c][kb * 32 + 16 + 4 * t];
    }
#pragma unroll
    for (int ni = 0; ni < 4; ni++) {
        const float2 sw = *(const float2*)&s.wd[st][kb][wn * 32 + ni * 8 + 2 * t];
#pragma unroll
        for (int mi = 0; mi < 4; mi++) {
            int c[4] = {0, 0, 0, 0};
            mma_s8(c, af[mi], bf[ni]);
            acc[mi][ni][0] = fmaf((float)c[0], sa[mi][0] * sw.x, acc[mi][ni][0]);
            acc[mi][ni][1] = fmaf((float)c[1], sa[mi][0] * sw.y, acc[mi][ni][1]);
            acc[mi][ni][2] = fmaf((float)c[2], sa[mi][1] * sw.x, acc[mi][ni][2]);
            acc[mi][ni][3] = fmaf((float)c[3], sa[mi][1] * sw.y, acc[mi][ni][3]);
        }
    }
}

__device__ __forceinline__ void gemm_store(const GemmArgs& g, int m0, int n0, int wm, int wn,
                                           const float (&acc)[4][4][4]) {
    const int lane = threadIdx.x & 31, gr = lane >> 2, t = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 4; mi++) {
#pragma unroll
        for (int ni = 0; ni < 4; ni++) {
#pragma unroll
            for (int half = 0; half < 2; half++) {
                const int r = m0 + wm * 64 + mi * 16 + gr + half * 8, c = n0 + wn * 32 + ni * 8 + 2 * t;
                if (r >= g.M) continue;
                const float v0 = acc[mi][ni][half * 2], v1 = acc[mi][ni][half * 2 + 1];
                if (g.out16) {
                    *(__half2*)(g.out16 + (size_t)r * g.N + c) = __floats2half2_rn(v0, v1);
                    continue;
                }
                float2* o = (float2*)(g.out + (size_t)r * g.N + c);
                if (g.accumulate) {
                    const float2 old = *o;
                    *o = make_float2(old.x + v0, old.y + v1);
                } else {
                    *o = make_float2(v0, v1);
                }
            }
        }
    }
}

// silu(gate) * up of the warps' tiles, quantized to Q8_0 as quant_block (ops.h) does. The up warps (wn 2, 3) hand their
// accumulators to the gate warps (wn 0, 1) through shared memory: the pair holds the same rows and columns in the same
// lanes.
__device__ void gemm_store_swiglu(GemmSmem& s, const GemmArgs& g, int m0, int n0, const float (&acc)[4][4][4]) {
    float* ex = reinterpret_cast<float*>(&s);
    const int lane = threadIdx.x & 31, gr = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5, wm = warp & 1,
              wn = warp >> 1;
    const int slot = (wm * 2 + (wn & 1)) * 64;
    __syncthreads();
    if (wn >= 2)
        for (int i = 0; i < 64; i++) ex[((slot + i) << 5) + lane] = acc[i >> 4][(i >> 2) & 3][i & 3];
    __syncthreads();
    if (wn >= 2) return;
    for (int mi = 0; mi < 4; mi++) {
        for (int half = 0; half < 2; half++) {
            float v[8], amax = 0.0f;
            for (int j = 0; j < 8; j++) {
                const int i = mi * 16 + (j >> 1) * 4 + half * 2 + (j & 1);
                const float x = acc[mi][j >> 1][half * 2 + (j & 1)], u = ex[((slot + i) << 5) + lane];
                v[j] = x / (1.0f + expf(-x)) * u;
                amax = fmaxf(amax, fabsf(v[j]));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            const float sc = amax / 127.0f, id = sc != 0.0f ? 1.0f / sc : 0.0f;
            const int r = m0 + wm * 64 + mi * 16 + gr + half * 8, c0 = n0 + wn * 32;
            if (r >= g.M) continue;
            for (int j = 0; j < 8; j++)
                g.oq[(size_t)r * g.N + c0 + (j >> 1) * 8 + 2 * t + (j & 1)] = (int8_t)roundf(v[j] * id);
            if (t == 0) g.od[(size_t)(c0 / 32) * g.ad_ld + r] = __half2float(__float2half_rn(sc));
        }
    }
}

__global__ void __launch_bounds__(kGemmThreads, 2) k_gemm_q8(GemmArgs g) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    GemmSmem& s = *reinterpret_cast<GemmSmem*>(smem_raw);
    const int warp = threadIdx.x >> 5, wm = warp & 1, wn = warp >> 1;
    const int m0 = blockIdx.y * kBM, n0 = blockIdx.x * (g.swiglu ? kBN / 2 : kBN), ntiles = g.K / kBK;
    float acc[4][4][4] = {};
    for (int p = 0; p < kStages - 1; p++) {
        if (p < ntiles) gemm_load(s, g, m0, n0, p, p);
        cp_commit();
    }
    for (int kt = 0; kt < ntiles; kt++) {
        cp_wait<kStages - 2>();
        __syncthreads();
        if (kt + kStages - 1 < ntiles) gemm_load(s, g, m0, n0, kt + kStages - 1, (kt + kStages - 1) % kStages);
        cp_commit();
        for (int kb = 0; kb < kBKB; kb++) gemm_block(s, kt % kStages, kb, wm, wn, acc);
    }
    cp_wait<0>();
    if (g.swiglu)
        gemm_store_swiglu(s, g, m0, n0, acc);
    else
        gemm_store(g, m0, n0, wm, wn, acc);
}

inline void launch_gemm(const GemmArgs& g, cudaStream_t st) {
    static const cudaError_t once =
        cudaFuncSetAttribute(k_gemm_q8, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(GemmSmem));
    TONA_CK(once);
    const dim3 grid(g.N / (g.swiglu ? kBN / 2 : kBN), (g.M + kBM - 1) / kBM);
    k_gemm_q8<<<grid, kGemmThreads, sizeof(GemmSmem), st>>>(g);
}

}  // namespace tona::qwen3_embed::cu
