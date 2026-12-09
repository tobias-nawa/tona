// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Dedicated Q4_K (GGML type 12) GEMM for RDNA4 (gfx12), bit-identical to k_gemm_q2<12>:
// - 32 KB XOR-swizzled LDS (no row padding -> 2 workgroups/CU at TT = 128, zero bank conflicts)
// - 16-byte superblock header loaded once per 256 K-elements by even lanes and shared via shfl (8x less)
// - 32-byte qs pair split across adjacent lanes (16 B/lane) and exchanged via shfl_xor(..., 1) (2x less)
// - Register-pipelined X and qs global loads overlapping the 4 WMMA K-steps
// - Exact FP32 FMA dequant via v_cvt_f32_ubyte0..3 + fma -> f16 (bit-identical to k_gemm_q2<12>)
#pragma once

#include "backends/hip/kernels/gemm/gemm_dev.h"
#include "backends/hip/kernels/matvec/matvec_dev.h"

namespace tona::gpu {
namespace {

#ifndef TONA_HIP_RDNA3
using half2v = _Float16 __attribute__((ext_vector_type(2)));

constexpr int Q4K_LD = 64;  // 64 halves = 128 B/row (no padding; XOR swizzle eliminates bank conflicts)

struct Q4kScale {
    float sc, bo;
};

__device__ __forceinline__ uint4 shfl_xor_u4(uint4 v, int mask) {
    return make_uint4(__shfl_xor(v.x, mask, WAVE), __shfl_xor(v.y, mask, WAVE), __shfl_xor(v.z, mask, WAVE),
                      __shfl_xor(v.w, mask, WAVE));
}

__device__ __forceinline__ uint4 shfl_even_u4(uint4 v) {
    const int src = (threadIdx.x & 31) & ~1;
    return make_uint4(__shfl(v.x, src, WAVE), __shfl(v.y, src, WAVE), __shfl(v.z, src, WAVE), __shfl(v.w, src, WAVE));
}

// Extract (scale, -min) for sub-block ib in 0..7 from a cached 16-byte Q4_K superblock header
__device__ __forceinline__ Q4kScale q4k_scale_min(uint4 hdr, int ib) {
    const float d = h2f_bits(hdr.x & 0xffffu);
    const float dm = h2f_bits(hdr.x >> 16);
    int sc, mn;
    if (ib < 4) {
        sc = (int)((hdr.y >> (8 * ib)) & 63u);
        mn = (int)((hdr.z >> (8 * ib)) & 63u);
    } else {
        const int r = ib - 4;
        const uint32_t q8 = (hdr.w >> (8 * r)) & 0xffu;
        const uint32_t q0 = (hdr.y >> (8 * r)) & 0xffu;
        const uint32_t q4 = (hdr.z >> (8 * r)) & 0xffu;
        sc = (int)((q8 & 0xFu) | ((q0 >> 6) << 4));
        mn = (int)((q8 >> 4) | ((q4 >> 6) << 4));
    }
    return {d * (float)sc, -dm * (float)mn};
}

// Unpack 4 nibbles (in low nibble of each byte of nib4) into two half2 values: bit-identical to deq_lds<12>
__device__ __forceinline__ void q4k_unpack4(uint32_t nib4, Q4kScale s, half2v& h0, half2v& h1) {
    const float f0 = s.sc * (float)(nib4 & 0xffu) + s.bo;
    const float f1 = s.sc * (float)((nib4 >> 8) & 0xffu) + s.bo;
    const float f2 = s.sc * (float)((nib4 >> 16) & 0xffu) + s.bo;
    const float f3 = s.sc * (float)((nib4 >> 24) & 0xffu) + s.bo;
    h0 = {(_Float16)f0, (_Float16)f1};
    h1 = {(_Float16)f2, (_Float16)f3};
}

// Unpack 16 bytes (16 nibbles, low if sh == 0 else high) into two swizzled half8 chunks in sb[dr][c8..c8+1]
__device__ __forceinline__ void q4k_store16(uint4 raw, int sh, Q4kScale s, _Float16* row_sb, int dr, int c8) {
    const uint32_t w[4] = {(raw.x >> sh) & 0x0F0F0F0Fu, (raw.y >> sh) & 0x0F0F0F0Fu, (raw.z >> sh) & 0x0F0F0F0Fu,
                           (raw.w >> sh) & 0x0F0F0F0Fu};
    const int sw = dr & 7;
#pragma unroll
    for (int p = 0; p < 2; p++) {
        half2v h[4];
        q4k_unpack4(w[2 * p], s, h[0], h[1]);
        q4k_unpack4(w[2 * p + 1], s, h[2], h[3]);
        half8 out;
        __builtin_memcpy(&out, h, 16);
        *reinterpret_cast<half8*>(row_sb + ((c8 + p) ^ sw) * 8) = out;
    }
}

template <int NI, int NJ>
__device__ __forceinline__ void mma_kstep_swiz(const _Float16* sa, const _Float16* sb, const WaveFrag f, int kk,
                                               float8 (&acc)[NI][NJ]) {
    const int c8 = (kk + f.kh) >> 3;
    half8 av[NI], bv[NJ];
#pragma unroll
    for (int i = 0; i < NI; i++) {
        const int r = f.wt + i * 16 + f.r;
        av[i] = *reinterpret_cast<const half8*>(&sa[r * Q4K_LD + (c8 ^ (r & 7)) * 8]);
    }
#pragma unroll
    for (int j = 0; j < NJ; j++) {
        const int r = f.wn + j * 16 + f.r;
        bv[j] = *reinterpret_cast<const half8*>(&sb[r * Q4K_LD + (c8 ^ (r & 7)) * 8]);
    }
#pragma unroll
    for (int i = 0; i < NI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av[i], bv[j], acc[i][j]);
}

template <int XR>
__device__ __forceinline__ void q4k_store_sa(_Float16* sa, int tid, const int4v (&xv)[XR]) {
    const int r0 = tid >> 3, c8 = tid & 7;
#pragma unroll
    for (int q = 0; q < XR; q++) {
        const int r = 32 * q + r0;
        *reinterpret_cast<int4v*>(&sa[r * Q4K_LD + (c8 ^ (r & 7)) * 8]) = xv[q];
    }
}

__device__ __forceinline__ void q4k_stage_sb(_Float16* sb, int dr, int dh, int k, uint4 hdr_even, uint4 qs_mine) {
    const uint4 hdr = shfl_even_u4(hdr_even);
    const uint4 qs_other = shfl_xor_u4(qs_mine, 1);
    const int ib = ((k >> 5) & 7) + dh;
    const Q4kScale s = q4k_scale_min(hdr, ib);
    const int sh = dh * 4;
    _Float16* row_sb = sb + dr * Q4K_LD;
    q4k_store16(qs_mine, sh, s, row_sb, dr, dh * 6);
    q4k_store16(qs_other, sh, s, row_sb, dr, dh * 2 + 2);
}

template <int TT>
__device__ __forceinline__ void q4k_run(GemmQArgs a) {
    constexpr int NI = TT / 32, XR = TT / 32;
    __shared__ __attribute__((aligned(16))) _Float16 sa[TT * Q4K_LD], sb[BN * Q4K_LD];
    const int b = blockIdx.x;
    int si = 0;
    while (si + 1 < a.nseg && b >= a.tile0[si + 1]) si++;
    const GemmQSeg& S = a.s[si];
    const int T = S.t, N = S.n, K = S.k;
    const int nt = (T + TT - 1) / TT, nn = (N + BN - 1) / BN;
    const TileOrigin o = tile_origin(b - a.tile0[si], nt, nn, TT, BN);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const bool half = T - o.t0 <= TT / 2;
    const WaveFrag f{(wave >> 2) * (TT / 2), (wave & 3) * 32, lane & 15, (lane >> 4) * 8};
    const int dr = tid >> 1, dh = tid & 1;
    const uint8_t* wrow = row_at<12>(S.w, min(o.n0 + dr, N - 1), S.row_bytes);
    const _Float16* xr[XR];
#pragma unroll
    for (int q = 0; q < XR; q++) xr[q] = S.x + (int64_t)min(o.t0 + 32 * q + (tid >> 3), T - 1) * S.ldx + (tid & 7) * 8;

    auto load_step = [&](int k, int4v(&xv)[XR], uint4& qs, uint4& hdr, bool need_hdr) {
        const uint8_t* blk = wrow + (k >> 8) * 144;
        if (need_hdr && dh == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        qs = *reinterpret_cast<const uint4*>(blk + 16 + ((k >> 6) & 3) * 32 + dh * 16);
#pragma unroll
        for (int q = 0; q < XR; q++) xv[q] = *reinterpret_cast<const int4v*>(xr[q] + k);
    };

    int4v xv[XR];
    uint4 qs{}, hdr{};
    load_step(0, xv, qs, hdr, true);
    q4k_store_sa<XR>(sa, tid, xv);
    q4k_stage_sb(sb, dr, dh, 0, hdr, qs);
    lds_sync();

    float8 acc[NI][2] = {};
    for (int k = 0; k < K; k += BK2) {
        const int kn = k + BK2;
        uint4 qs_n{}, hdr_n = hdr;
        int4v xv_n[XR];
        if (kn < K) load_step(kn, xv_n, qs_n, hdr_n, (kn & 255) == 0);
        if (!half || wave < 4) {
#pragma unroll
            for (int kk = 0; kk < BK2; kk += 16) mma_kstep_swiz<NI, 2>(sa, sb, f, kk, acc);
        }
        lds_sync();
        if (kn < K) {
            hdr = hdr_n;
            q4k_store_sa<XR>(sa, tid, xv_n);
            q4k_stage_sb(sb, dr, dh, kn, hdr, qs_n);
            lds_sync();
        }
    }
    if (!half || wave < 4) store_tile_q<NI, 2>(&S, o, f, acc);
}
#endif

// Always defined so the host stub matches every offload arch; launch_gemm_q only dispatches it on gfx12.
template <int TT>
__global__ __launch_bounds__(256, 2) void k_gemm_q4k(GemmQArgs a) {
#ifdef TONA_HIP_RDNA3
    (void)a;
#else
    q4k_run<TT>(a);
#endif
}

}  // namespace
}  // namespace tona::gpu
