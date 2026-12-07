// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// WMMA FP16 linear projection kernel for the standalone GPU LiLiCorr scorer (lilicorr_gpu_kernels.hip).
// Tile: BM=64 x BN=16 x BK=32 with 4 waves (128 threads, 16x16 per wave, 6.4 KB LDS), so out=1024 launches 64
// workgroups (2 WGs/CU on RX 9060 XT) and feeds RDNA3/RDNA4 16x16x16 FP16 WMMA units directly.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "backends/hip/kernels/mega_dev.h"
#include "backends/hip/kernels/wmma_f16.h"
#include "backends/hip/runtime/lilicorr_gpu.h"

namespace tona::gpu::lc {
namespace {

constexpr int kLcBm = 64;
constexpr int kLcBn = 16;
constexpr int kLcBk = 32;
constexpr int kLcLd = kLcBk + 8;  // 40 halves = 80 bytes: 16-byte aligned, bank-conflict free

// NVFP4 E2M1 doubled codes (matches gguf/quant.cpp kFp4Doubled)
__device__ constexpr float kFp4Doubled[16] = {0.0f, 1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
                                              0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};

// UE4M3 scale byte halved (exact match to gguf/quant.cpp ue4m3_half and matvec_q8_nvfp4.h)
__device__ __forceinline__ float lc_ue4m3_half(uint32_t x) {
    if (x == 0x7Fu) return 0.0f;
    if ((x & 0x78u) == 0u) return (float)(x & 7u) * 0x1p-10f;
    return __uint_as_float(((x & 0x7Fu) + (119u << 3)) << 20);
}

// Loads a 64x32 tile of X (F32) into row-major _Float16 sa[64][40] (float4 coalesced when in % 4 == 0).
__device__ __forceinline__ void load_x_wmma(const LinearArgs& a, int64_t m0, int64_t k0, int tid, _Float16* sa) {
    const int64_t in = a.L.in;
    if ((in & 3) == 0 && k0 + 32 <= in) {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int idx = tid + q * 128, r = idx >> 3, c = (idx & 7) << 2;
            const float4 v = m0 + r < a.nb ? *reinterpret_cast<const float4*>(a.x + (m0 + r) * in + k0 + c)
                                           : make_float4(0, 0, 0, 0);
            _Float16* dst = sa + r * kLcLd + c;
            dst[0] = (_Float16)v.x, dst[1] = (_Float16)v.y, dst[2] = (_Float16)v.z, dst[3] = (_Float16)v.w;
        }
        return;
    }
    for (int i = tid; i < kLcBm * kLcBk; i += 128) {
        const int r = i >> 5, c = i & 31;
        sa[r * kLcLd + c] = (_Float16)((m0 + r < a.nb && k0 + c < in) ? a.x[(m0 + r) * in + k0 + c] : 0.0f);
    }
}

// Loads a 16x32 FP16 tile of W into row-major _Float16 sb[16][40] (8-byte coalesced when in % 4 == 0).
__device__ __forceinline__ void load_w_f16_wmma(const Linear& L, int64_t n0, int64_t k0, int tid, _Float16* sb) {
    const auto* wh = static_cast<const _Float16*>(L.w);
    if ((L.in & 3) == 0 && k0 + 32 <= L.in) {
        const int r = tid >> 3, c = (tid & 7) << 2;
        uint2 v = {0u, 0u};
        if (n0 + r < L.out) v = *reinterpret_cast<const uint2*>(wh + (n0 + r) * L.in + k0 + c);
        *reinterpret_cast<uint2*>(sb + r * kLcLd + c) = v;
        return;
    }
    for (int i = tid; i < kLcBn * kLcBk; i += 128) {
        const int r = i >> 5, c = i & 31;
        sb[r * kLcLd + c] = (n0 + r < L.out && k0 + c < L.in) ? wh[(n0 + r) * L.in + k0 + c] : (_Float16)0.0f;
    }
}

// Loads a 16x32 NVFP4 tile of W into row-major _Float16 sb[16][40] (128 threads = 16 rows x 2 sub-blocks x 4 pairs).
__device__ __forceinline__ void load_w_nvfp4_wmma(const Linear& L, int64_t n0, int64_t k0, int tid, _Float16* sb) {
    const int r = tid >> 3, sb_loc = (tid >> 2) & 1, pair = tid & 3;
    const int64_t row = n0 + r;
    const int c0 = sb_loc * 16 + pair * 2;
    _Float16* dst = sb + r * kLcLd;
    if (row >= L.out) {
        dst[c0] = (_Float16)0.0f, dst[c0 + 1] = (_Float16)0.0f;
        dst[c0 + 8] = (_Float16)0.0f, dst[c0 + 9] = (_Float16)0.0f;
        return;
    }
    const int sb_idx = (int)((k0 >> 4) & 2) + sb_loc;
    const int64_t row_bytes = (L.in / 64) * 36;
    const uint8_t* blk = static_cast<const uint8_t*>(L.w) + row * row_bytes + (k0 / 64) * 36;
    const float d = lc_ue4m3_half(blk[sb_idx]);
    const uint32_t q2 = *reinterpret_cast<const uint16_t*>(blk + 4 + sb_idx * 8 + pair * 2);
    const uint32_t b0 = q2 & 0xFFu, b1 = q2 >> 8;
    dst[c0 + 0] = (_Float16)(kFp4Doubled[b0 & 0x0Fu] * d);
    dst[c0 + 8] = (_Float16)(kFp4Doubled[b0 >> 4] * d);
    dst[c0 + 1] = (_Float16)(kFp4Doubled[b1 & 0x0Fu] * d);
    dst[c0 + 9] = (_Float16)(kFp4Doubled[b1 >> 4] * d);
}

struct LcWavePos {
    int wt, r, kh;
};

__device__ __forceinline__ wmma_float8 lc_wmma_kstep(const _Float16* sa, const _Float16* sb, LcWavePos w, int kk,
                                                     wmma_float8 acc) {
#ifdef TONA_HIP_RDNA3
    const auto av = *reinterpret_cast<const wmma_half16*>(&sa[(w.wt + w.r) * kLcLd + kk]);
    const auto bv = *reinterpret_cast<const wmma_half16*>(&sb[w.r * kLcLd + kk]);
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av, bv, acc);
#else
    const auto av = *reinterpret_cast<const wmma_half8*>(&sa[(w.wt + w.r) * kLcLd + kk + w.kh]);
    const auto bv = *reinterpret_cast<const wmma_half8*>(&sb[w.r * kLcLd + kk + w.kh]);
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, acc);
#endif
}

// WMMA FP16 GEMM: Y[nb][out] = X[nb][in] * W[out][in]^T * scale + bias (optional SiLU, residual).
__global__ void __launch_bounds__(128) k_lc_linear(LinearArgs a) {
    __shared__ __attribute__((aligned(16))) _Float16 sa[kLcBm * kLcLd];
    __shared__ __attribute__((aligned(16))) _Float16 sb[kLcBn * kLcLd];
    const int tid = threadIdx.x, wv = tid >> 5, lane = tid & 31;
    const LcWavePos w = {wv * 16, lane & 15, (lane >> 4) * 8};
    const int64_t n0 = (int64_t)blockIdx.x * kLcBn, m0 = (int64_t)blockIdx.y * kLcBm;
    wmma_float8 acc = {};
    for (int64_t k0 = 0; k0 < a.L.in; k0 += kLcBk) {
        load_x_wmma(a, m0, k0, tid, sa);
        if (a.L.type == 1)
            load_w_f16_wmma(a.L, n0, k0, tid, sb);
        else
            load_w_nvfp4_wmma(a.L, n0, k0, tid, sb);
        __syncthreads();
        acc = lc_wmma_kstep(sa, sb, w, 0, acc);
        acc = lc_wmma_kstep(sa, sb, w, 16, acc);
        __syncthreads();
    }
    const int64_t col = n0 + w.r;
    if (col >= a.L.out) return;
    const float bias = a.L.bias ? a.L.bias[col] : 0.0f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
        const int64_t row = m0 + w.wt + wmma_row(w.kh, e);
        if (row >= a.nb) continue;
        float v = acc[e] * a.L.scale + bias;
        if (a.silu) v = silu_f(v);
        if (a.add_res)
            a.y[row * a.L.out + col] += v;
        else
            a.y[row * a.L.out + col] = v;
    }
}

}  // namespace
}  // namespace tona::gpu::lc
