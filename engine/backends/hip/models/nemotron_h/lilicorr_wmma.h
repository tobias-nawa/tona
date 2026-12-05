// RDNA4 Ozaki-2 FP16 WMMA GEMM for LiLiCorr linear layers (NVFP4 weights are exact in FP16 so only X splits into
// hi+lo; F32 weights split both X and W). Keeps < 1e-6 error vs FP32 reference while running on WMMA matrix units.
// Included by models/nemotron_h/lilicorr_gpu_kernels.hip.
#pragma once

#include "backends/hip/kernels/wmma_f16.h"

namespace tona::gpu::lc {
namespace {

#ifndef TONA_HIP_RDNA3

constexpr int kWmM = 64;
constexpr int kWmN = 32;
constexpr int kWmK = 32;
constexpr int kWmLd = 40;  // +8 padding avoids LDS bank conflicts on half8 reads

template <bool kNvfp4>
struct LcWmmaSm {
    _Float16 Ah[kWmM * kWmLd], Al[kWmM * kWmLd];
    _Float16 Bh[kWmN * kWmLd], Bl[kWmN * kWmLd];
};

template <>
struct LcWmmaSm<true> {
    _Float16 Ah[kWmM * kWmLd], Al[kWmM * kWmLd];
    _Float16 Bh[kWmN * kWmLd];
};

__device__ __forceinline__ void lc_wmma_load_x(const LinearArgs& a, int64_t m0, int64_t k0, _Float16* Ah,
                                               _Float16* Al) {
    const int tid = (int)threadIdx.x;
    const int64_t in = a.L.in;
    if ((in & 3) == 0 && k0 + kWmK <= in) {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int idx = tid + q * 128, r = idx >> 3, c = (idx & 7) << 2;
            const float4 v = m0 + r < a.nb ? *reinterpret_cast<const float4*>(a.x + (m0 + r) * in + k0 + c)
                                           : make_float4(0, 0, 0, 0);
            const _Float16 h0 = (_Float16)v.x, h1 = (_Float16)v.y, h2 = (_Float16)v.z, h3 = (_Float16)v.w;
            _Float16* const dh = Ah + r * kWmLd + c;
            _Float16* const dl = Al + r * kWmLd + c;
            dh[0] = h0, dh[1] = h1, dh[2] = h2, dh[3] = h3;
            dl[0] = (_Float16)(v.x - (float)h0), dl[1] = (_Float16)(v.y - (float)h1);
            dl[2] = (_Float16)(v.z - (float)h2), dl[3] = (_Float16)(v.w - (float)h3);
        }
        return;
    }
    for (int i = tid; i < kWmM * kWmK; i += 128) {
        const int r = i >> 5, c = i & 31;
        const float v = (m0 + r < a.nb && k0 + c < in) ? a.x[(m0 + r) * in + k0 + c] : 0.0f;
        const _Float16 h = (_Float16)v;
        Ah[r * kWmLd + c] = h, Al[r * kWmLd + c] = (_Float16)(v - (float)h);
    }
}

__device__ __forceinline__ void lc_wmma_load_w_nvfp4(const Linear& L, int64_t n0, int64_t k0, int tid, _Float16* Bh) {
    const int r = tid >> 2, g = tid & 3, sb_loc = g >> 1, h = g & 1;
    const int64_t row = n0 + r;
    const int c0 = sb_loc * 16 + h * 4;
    _Float16* const dst = Bh + r * kWmLd + c0;
    if (row >= L.out) {
#pragma unroll
        for (int j = 0; j < 4; j++) dst[j] = (_Float16)0.0f, dst[j + 8] = (_Float16)0.0f;
        return;
    }
    const int sb = (int)((k0 >> 4) & 2) + sb_loc;
    const int64_t row_bytes = (L.in / 64) * 36;
    const uint8_t* blk = static_cast<const uint8_t*>(L.w) + row * row_bytes + (k0 / 64) * 36;
    const float d = lc_ue4m3_half(blk[sb]);
    const uint8_t* qs = blk + 4 + sb * 8 + h * 4;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const uint8_t q = qs[j];
        dst[j] = (_Float16)(kFp4Doubled[q & 0x0F] * d);
        dst[j + 8] = (_Float16)(kFp4Doubled[q >> 4] * d);
    }
}

__device__ __forceinline__ void lc_wmma_load_w_f32(const Linear& L, int64_t n0, int64_t k0, int tid, _Float16* Bh,
                                                   _Float16* Bl) {
    const auto* wf = static_cast<const float*>(L.w);
    if ((L.in & 3) == 0 && k0 + kWmK <= L.in) {
#pragma unroll
        for (int q = 0; q < 2; q++) {
            const int idx = tid + q * 128, r = idx >> 3, c = (idx & 7) << 2;
            const float4 v = n0 + r < L.out ? *reinterpret_cast<const float4*>(wf + (n0 + r) * L.in + k0 + c)
                                            : make_float4(0, 0, 0, 0);
            const _Float16 h0 = (_Float16)v.x, h1 = (_Float16)v.y, h2 = (_Float16)v.z, h3 = (_Float16)v.w;
            _Float16* const dh = Bh + r * kWmLd + c;
            _Float16* const dl = Bl + r * kWmLd + c;
            dh[0] = h0, dh[1] = h1, dh[2] = h2, dh[3] = h3;
            dl[0] = (_Float16)(v.x - (float)h0), dl[1] = (_Float16)(v.y - (float)h1);
            dl[2] = (_Float16)(v.z - (float)h2), dl[3] = (_Float16)(v.w - (float)h3);
        }
        return;
    }
    for (int i = tid; i < kWmN * kWmK; i += 128) {
        const int r = i >> 5, c = i & 31;
        const float v = (n0 + r < L.out && k0 + c < L.in) ? wf[(n0 + r) * L.in + k0 + c] : 0.0f;
        const _Float16 h = (_Float16)v;
        Bh[r * kWmLd + c] = h, Bl[r * kWmLd + c] = (_Float16)(v - (float)h);
    }
}

__device__ __forceinline__ void lc_wmma_store(const LinearArgs& a, const wmma_float8 (&acc_hi)[2],
                                              const wmma_float8 (&acc_lo)[2], int64_t m0, int64_t col) {
    if (col >= a.L.out) return;
    const int lane = (int)threadIdx.x & 31, wave = (int)threadIdx.x >> 5;
    const int kh = (lane >> 4) * 8, wt = (wave >> 1) * 32;
    const float b = a.L.bias ? a.L.bias[col] : 0.0f;
#pragma unroll
    for (int i = 0; i < 2; i++) {
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int64_t row = m0 + wt + i * 16 + wmma_row(kh, e);
            if (row >= a.nb) continue;
            float v = (acc_hi[i][e] + acc_lo[i][e]) * a.L.scale + b;
            if (a.silu) v = silu_f(v);
            float& dst = a.y[row * a.L.out + col];
            dst = a.add_res ? dst + v : v;
        }
    }
}

template <bool kNvfp4>
__global__ void __launch_bounds__(128) k_lc_linear_wmma(LinearArgs a) {
    __shared__ __attribute__((aligned(16))) LcWmmaSm<kNvfp4> sm;
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int r16 = lane & 15, kh = (lane >> 4) * 8;
    const int wt = (wave >> 1) * 32, wn = (wave & 1) * 16;
    const int64_t n0 = (int64_t)blockIdx.x * kWmN, m0 = (int64_t)blockIdx.y * kWmM;
    wmma_float8 acc_hi[2] = {}, acc_lo[2] = {};
    for (int64_t k0 = 0; k0 < a.L.in; k0 += kWmK) {
        lc_wmma_load_x(a, m0, k0, sm.Ah, sm.Al);
        if constexpr (kNvfp4)
            lc_wmma_load_w_nvfp4(a.L, n0, k0, tid, sm.Bh);
        else
            lc_wmma_load_w_f32(a.L, n0, k0, tid, sm.Bh, sm.Bl);
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kWmK; kk += 16) {
            const wmma_half8 bh = *reinterpret_cast<const wmma_half8*>(&sm.Bh[(wn + r16) * kWmLd + kk + kh]);
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const wmma_half8 ah =
                    *reinterpret_cast<const wmma_half8*>(&sm.Ah[(wt + i * 16 + r16) * kWmLd + kk + kh]);
                const wmma_half8 al =
                    *reinterpret_cast<const wmma_half8*>(&sm.Al[(wt + i * 16 + r16) * kWmLd + kk + kh]);
                acc_hi[i] = wmma_f16_w32(ah, bh, acc_hi[i]);
                acc_lo[i] = wmma_f16_w32(al, bh, acc_lo[i]);
                if constexpr (!kNvfp4) {
                    const wmma_half8 bl = *reinterpret_cast<const wmma_half8*>(&sm.Bl[(wn + r16) * kWmLd + kk + kh]);
                    acc_lo[i] = wmma_f16_w32(ah, bl, acc_lo[i]);
                }
            }
        }
        __syncthreads();
    }
    lc_wmma_store(a, acc_hi, acc_lo, m0, n0 + wn + r16);
}

#endif

}  // namespace
}  // namespace tona::gpu::lc
