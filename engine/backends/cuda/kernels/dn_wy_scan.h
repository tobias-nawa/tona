// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chunked WY/UT Gated DeltaNet prefill, part 2 of 2: the state loop over the chunks (see dn_wy_prep.h for the math,
// the mma shape and the fragment layout). The state is kept transposed as S^T[v][k], which is its layout in memory, so
// a warp holds 16 v rows x 128 k columns in 64 accumulator registers. With v as the row index the product
// Delta^T = U^T - S^T * W^T has t in its column index, which is the k index of the next products
// (O^T = S^T * Qdec^T + Delta^T * M^T and S^T += Delta^T * Kt^T), so Delta^T never leaves the registers.
#pragma once
#include "backends/cuda/kernels/dn_wy_prep.h"
#include "base/env.h"

namespace tona::cuda::kern {

constexpr int kWyScanWarps = 4;  // each warp owns 16 v rows

static __device__ __forceinline__ void wy_state_frags(const float (&s)[16][4], uint32_t (&f)[8][4]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        f[i][0] = wy_pack(s[2 * i][0], s[2 * i][1]);
        f[i][1] = wy_pack(s[2 * i][2], s[2 * i][3]);
        f[i][2] = wy_pack(s[2 * i + 1][0], s[2 * i + 1][1]);
        f[i][3] = wy_pack(s[2 * i + 1][2], s[2 * i + 1][3]);
    }
}

// Delta^T = U^T - S^T * W^T for 32 tokens, as accumulators d[t tile][4] (rows v, columns t)
static __device__ __forceinline__ void wy_delta(const uint32_t (&sf)[8][4], const __half* ut_row0,
                                                const __half* ut_row8, const __half* wc, int g, int t4,
                                                float (&d)[4][4]) {
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const __half2 u0 = *reinterpret_cast<const __half2*>(ut_row0 + n * 8 + 2 * t4);
        const __half2 u1 = *reinterpret_cast<const __half2*>(ut_row8 + n * 8 + 2 * t4);
        d[n][0] = __low2float(u0);
        d[n][1] = __high2float(u0);
        d[n][2] = __low2float(u1);
        d[n][3] = __high2float(u1);
    }
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint32_t na[4] = {sf[s][0] ^ 0x80008000u, sf[s][1] ^ 0x80008000u, sf[s][2] ^ 0x80008000u,
                                sf[s][3] ^ 0x80008000u};
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const __half* b = wc + (n * 8 + g) * kWyDim + s * 16 + 2 * t4;
            wy_mma(d[n], na, wy_ld32(b), wy_ld32(b + 8));
        }
    }
}

static __device__ __forceinline__ void wy_delta_frags(const float (&d)[4][4], uint32_t (&f)[2][4]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        f[i][0] = wy_pack(d[2 * i][0], d[2 * i][1]);
        f[i][1] = wy_pack(d[2 * i][2], d[2 * i][3]);
        f[i][2] = wy_pack(d[2 * i + 1][0], d[2 * i + 1][1]);
        f[i][3] = wy_pack(d[2 * i + 1][2], d[2 * i + 1][3]);
    }
}

// O^T = S^T * Qdec^T + Delta^T * M^T with Qdec[t][k] = q[t][k] * exp(G[t]) read from the float rows of q
static __device__ __forceinline__ void wy_out(const uint32_t (&sf)[8][4], const uint32_t (&df)[2][4], const float* qc,
                                              int q_stride, const float* gc, const __half* mc, int g, int t4,
                                              float (&o)[4][4]) {
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const float eg = __expf(gc[n * 8 + g]);
        const float* qr = qc + static_cast<int64_t>(n * 8 + g) * q_stride + 2 * t4;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 lo = *reinterpret_cast<const float2*>(qr + s * 16);
            const float2 hi = *reinterpret_cast<const float2*>(qr + s * 16 + 8);
            wy_mma(o[n], sf[s], wy_pack(lo.x * eg, lo.y * eg), wy_pack(hi.x * eg, hi.y * eg));
        }
#pragma unroll
        for (int ts = 0; ts < 2; ++ts) {
            const __half* b = mc + (n * 8 + g) * kWyBt + ts * 16 + 2 * t4;
            wy_mma(o[n], df[ts], wy_ld32(b), wy_ld32(b + 8));
        }
    }
}

// S^T = exp(G[31]) * S^T + Delta^T * Kt^T
static __device__ __forceinline__ void wy_update(float (&s)[16][4], const uint32_t (&df)[2][4], const __half* ktc,
                                                 float cdec, int g, int t4) {
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) s[nt][e] *= cdec;
#pragma unroll
        for (int ts = 0; ts < 2; ++ts) {
            const __half* b = ktc + (nt * 8 + g) * kWyBt + ts * 16 + 2 * t4;
            wy_mma(s[nt], df[ts], wy_ld32(b), wy_ld32(b + 8));
        }
    }
}

// Per (V head j, group of 64 v rows): the sequential loop over the chunks. blockIdx.x = j, blockIdx.y = row group
static __global__ void __launch_bounds__(32 * kWyScanWarps) k_dn_wy_scan(DnWyArgs a) {
    const int j = blockIdx.x, kh = j % a.k_heads;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t4 = lane & 3;
    const int v0 = (blockIdx.y * kWyScanWarps + w) * 16;
    const DnWyPtrs p = dn_wy_ptrs(a);
    const int64_t n_wy = static_cast<int64_t>(a.nc) * kWyBt;
    const int vd = a.v_heads * kWyDim;
    const float inv_s = rsqrtf(static_cast<float>(kWyDim));
    float* st = a.state + static_cast<int64_t>(j) * kWyDim * kWyDim;
    float s[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const float2 r0 = *reinterpret_cast<const float2*>(st + (v0 + g) * kWyDim + nt * 8 + 2 * t4);
        const float2 r8 = *reinterpret_cast<const float2*>(st + (v0 + g + 8) * kWyDim + nt * 8 + 2 * t4);
        s[nt][0] = r0.x;
        s[nt][1] = r0.y;
        s[nt][2] = r8.x;
        s[nt][3] = r8.y;
    }
    const __half* ut = p.ut + static_cast<int64_t>(j) * kWyDim * n_wy;
    for (int c = 0; c < a.nc; ++c) {
        const int t0 = c * kWyBt;
        const __half* wc = p.w + (static_cast<int64_t>(j) * n_wy + t0) * kWyDim;
        const float* gc = p.g + static_cast<int64_t>(j) * n_wy + t0;
        uint32_t sf[8][4];
        wy_state_frags(s, sf);
        float d[4][4];
        wy_delta(sf, ut + (v0 + g) * n_wy + t0, ut + (v0 + g + 8) * n_wy + t0, wc, g, t4, d);
        uint32_t df[2][4];
        wy_delta_frags(d, df);
        float o[4][4] = {};
        const float* qc = a.q + (static_cast<int64_t>(t0) * a.k_heads + kh) * kWyDim;
        wy_out(sf, df, qc, a.k_heads * kWyDim, gc, p.m + (static_cast<int64_t>(j) * a.nc + c) * kWyBt * kWyBt, g, t4,
               o);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int t = t0 + n * 8 + 2 * t4 + (e & 1), v = v0 + g + 8 * (e >> 1);
                a.out[static_cast<int64_t>(t) * vd + j * kWyDim + v] = o[n][e] * inv_s;
            }
        }
        wy_update(s, df, p.kt + (static_cast<int64_t>(j) * a.nc + c) * kWyDim * kWyBt, __expf(gc[kWyBt - 1]), g, t4);
    }
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        *reinterpret_cast<float2*>(st + (v0 + g) * kWyDim + nt * 8 + 2 * t4) = make_float2(s[nt][0], s[nt][1]);
        *reinterpret_cast<float2*>(st + (v0 + g + 8) * kWyDim + nt * 8 + 2 * t4) = make_float2(s[nt][2], s[nt][3]);
    }
}

// Whole chunks of a prefill pass in segments that fit `scratch_bytes`; returns the number of tokens handled (a multiple
// of 32). The caller runs the remaining tokens (fewer than 32, or all when this returns 0) with the serial kernel.
inline int launch_dn_wy(const DeltaNetArgs& a, void* scratch, size_t scratch_bytes, cudaStream_t st) {
    if (a.head_dim != kWyDim || a.v_heads <= 0) return 0;
    const int nc_all = a.nb / kWyBt;
    const int seg = static_cast<int>(scratch_bytes / dn_wy_scratch_bytes(a.v_heads, 1));
    if (nc_all == 0 || seg == 0) return 0;
    for (int c0 = 0; c0 < nc_all; c0 += seg) {
        const int nc = nc_all - c0 < seg ? nc_all - c0 : seg;
        const int64_t t0 = static_cast<int64_t>(c0) * kWyBt;
        const DnWyArgs w{a.q + t0 * a.k_heads * kWyDim,
                         a.k + t0 * a.k_heads * kWyDim,
                         a.v + t0 * a.v_heads * kWyDim,
                         a.beta + t0 * a.v_heads,
                         a.alpha + t0 * a.v_heads,
                         a.dt_bias,
                         a.a_log,
                         a.state,
                         a.out + t0 * a.v_heads * kWyDim,
                         scratch,
                         nc,
                         a.k_heads,
                         a.v_heads};
        k_dn_wy_prep<<<dim3(a.v_heads, nc), 128, 0, st>>>(w);
        k_dn_wy_scan<<<dim3(a.v_heads, kWyDim / (16 * kWyScanWarps)), 32 * kWyScanWarps, 0, st>>>(w);
    }
    return nc_all * kWyBt;
}

// TONA_DN_WY=1 runs the chunked kernels for DeltaNet prefill, 0 the serial kernel. The default is the value the common
// test measured (research/measurements/2026-12-24-cuda-dn-wy.md).
inline bool dn_wy_enabled() {
    static const bool on = tona::env::integer("TONA_DN_WY", 0) != 0;
    return on;
}

// The serial kernel's arguments for the tokens from t0 on
inline DeltaNetArgs dn_args_from(DeltaNetArgs a, int t0) {
    const int64_t kq = static_cast<int64_t>(t0) * a.k_heads * a.head_dim;
    const int64_t vq = static_cast<int64_t>(t0) * a.v_heads * a.head_dim;
    a.q += kq;
    a.k += kq;
    a.v += vq;
    a.z += vq;
    a.out += vq;
    a.beta += static_cast<int64_t>(t0) * a.v_heads;
    a.alpha += static_cast<int64_t>(t0) * a.v_heads;
    a.nb -= t0;
    return a;
}

}  // namespace tona::cuda::kern
