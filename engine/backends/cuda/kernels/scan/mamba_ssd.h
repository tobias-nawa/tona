// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chunked state-space duality (SSD, Dao and Gu, arXiv 2405.21060) form of the Mamba-2 prefill scan on tensor cores
// (mma.sync.aligned.m16n8k16, f16 inputs, f32 accumulators; sm_80 or higher; register layout in dn_wy_prep.h). The
// serial scan (mamba2.h, k_mamba_scan_warp_128) walks the tokens one at a time. Here a block owns one head (64 rows p
// of the state x 128 columns n, 16 rows per warp, in 64 accumulator registers per thread) and walks chunks of 32
// tokens:
//   cs_t = running sum of dt * A inside the chunk
//   y_t[p] = exp(cs_t) * sum_n S[p][n] C_t[n]  +  sum_{s <= t} (C_t . B_s) exp(cs_t - cs_s) dt_s x_s[p]  +  D x_t[p]
//   S'[p][n] = exp(cs_31) S[p][n] + sum_s exp(cs_31 - cs_s) dt_s x_s[p] B_s[n]
// Every exponent is at most zero. This reorders the sums of the serial scan and rounds the matrix operands to f16, so
// its results differ from the serial scan by rounding (the HIP kernel of the same form,
// hip/models/nemotron_h/prefill_mamba_ssd.hip, is tested with a bound of 3e-3 of the largest value). The tokens left
// over after the last whole chunk run in the serial kernel. Shared memory: 40.7 KB per block.
#pragma once
#include "backends/cuda/kernels/mamba2.h"
#include "backends/cuda/kernels/scan/tc_frag.h"
#include "base/env.h"

namespace tona::cuda::kern {

constexpr int kSsdQ = 32;     // tokens per chunk
constexpr int kSsdP = 64;     // rows per head (the kernel is written for this)
constexpr int kSsdN = 128;    // state size
constexpr int kSsdLdc = 136;  // halves per row of a 128-wide tile
constexpr int kSsdLds = 40;   // halves per row of a 32-wide tile

struct SsdSmem {
    __half c[kSsdQ * kSsdLdc];    // C[t][n]
    __half b[kSsdQ * kSsdLdc];    // B[s][n]
    __half bt[kSsdN * kSsdLds];   // B[s][n] as [n][s]
    __half xdt[kSsdP * kSsdLds];  // dt_s x_s[p] as [p][s]
    __half xw[kSsdP * kSsdLds];   // exp(cs_31 - cs_s) dt_s x_s[p] as [p][s]
    __half m[kSsdQ * kSsdLds];    // (C_t . B_s) exp(cs_t - cs_s), zero for s > t, as [t][s]
    float cs[kSsdQ], dt[kSsdQ];
};

// Gates of the chunk: dt_s and the running sum cs of dt * A (inclusive scan in warp 0)
static __device__ __forceinline__ void ssd_gates(const MambaScanArgs& a, SsdSmem& sm, int h, int t0) {
    if (threadIdx.x >= kSsdQ) return;
    const int t = t0 + threadIdx.x;
    const float raw = a.dt_in[static_cast<int64_t>(t) * a.dt_stride + a.dt_off + h] * a.in_scale + a.dt_bias[h];
    const float dt = mamba_softplus(raw);
    float cs = dt * a.a_vec[h];
#pragma unroll
    for (int off = 1; off < kSsdQ; off <<= 1) {
        const float up = __shfl_up_sync(0xFFFFFFFFu, cs, off);
        if (threadIdx.x >= off) cs += up;
    }
    sm.dt[threadIdx.x] = dt;
    sm.cs[threadIdx.x] = cs;
}

// B and C rows of the chunk (float4 loads), and x scaled by dt and the decay to the end of the chunk
static __device__ __forceinline__ void ssd_load(const MambaScanArgs& a, SsdSmem& sm, int h, int g, int t0) {
    const int tid = threadIdx.x;
    const float cend = sm.cs[kSsdQ - 1];
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128, t = idx >> 5, n4 = (idx & 31) * 4;
        const float* row = a.conv + static_cast<int64_t>(t0 + t) * a.conv_dim + a.inner;
        const float4 bv = *reinterpret_cast<const float4*>(row + g * kSsdN + n4);
        const float4 cv = *reinterpret_cast<const float4*>(row + (a.groups + g) * kSsdN + n4);
        *reinterpret_cast<uint2*>(&sm.b[t * kSsdLdc + n4]) = make_uint2(wy_pack(bv.x, bv.y), wy_pack(bv.z, bv.w));
        *reinterpret_cast<uint2*>(&sm.c[t * kSsdLdc + n4]) = make_uint2(wy_pack(cv.x, cv.y), wy_pack(cv.z, cv.w));
        sm.bt[(n4 + 0) * kSsdLds + t] = __float2half(bv.x);
        sm.bt[(n4 + 1) * kSsdLds + t] = __float2half(bv.y);
        sm.bt[(n4 + 2) * kSsdLds + t] = __float2half(bv.z);
        sm.bt[(n4 + 3) * kSsdLds + t] = __float2half(bv.w);
    }
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 128, s = idx >> 4, p4 = (idx & 15) * 4;
        const float4 xv =
            *reinterpret_cast<const float4*>(a.conv + static_cast<int64_t>(t0 + s) * a.conv_dim + h * kSsdP + p4);
        const float xd = sm.dt[s], xe = xd * __expf(cend - sm.cs[s]);
        const float x[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            sm.xdt[(p4 + e) * kSsdLds + s] = __float2half(x[e] * xd);
            sm.xw[(p4 + e) * kSsdLds + s] = __float2half(x[e] * xe);
        }
    }
}

// M[t][s] = (C_t . B_s) exp(cs_t - cs_s) for s <= t: Gram tile over the 128 state columns, warp w owns rows
// 16 * (w / 2) and columns 16 * (w % 2)
static __device__ __forceinline__ void ssd_scores(SsdSmem& sm) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t4 = lane & 3;
    const int m0 = (w >> 1) * 16, n0 = (w & 1) * 16;
    float acc[2][4] = {};
#pragma unroll
    for (int kk = 0; kk < kSsdN; kk += 16) {
        const uint32_t a[4] = {wy_ld32(&sm.c[(m0 + g) * kSsdLdc + kk + 2 * t4]),
                               wy_ld32(&sm.c[(m0 + g + 8) * kSsdLdc + kk + 2 * t4]),
                               wy_ld32(&sm.c[(m0 + g) * kSsdLdc + kk + 8 + 2 * t4]),
                               wy_ld32(&sm.c[(m0 + g + 8) * kSsdLdc + kk + 8 + 2 * t4])};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const __half* b = &sm.b[(n0 + nt * 8 + g) * kSsdLdc + kk + 2 * t4];
            wy_mma(acc[nt], a, wy_ld32(b), wy_ld32(b + 8));
        }
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int h2 = 0; h2 < 2; ++h2) {
            const int t = m0 + g + 8 * h2, s = n0 + nt * 8 + 2 * t4;
            float v[2];
#pragma unroll
            for (int e = 0; e < 2; ++e)
                v[e] = s + e <= t ? acc[nt][2 * h2 + e] * __expf(sm.cs[t] - sm.cs[s + e]) : 0.0f;
            *reinterpret_cast<uint32_t*>(&sm.m[t * kSsdLds + s]) = wy_pack(v[0], v[1]);
        }
    }
}

// O^T[p][t] of 32 tokens for the warp's 16 rows, then y = O + D x to global
static __device__ __forceinline__ void ssd_output(const MambaScanArgs& a, const SsdSmem& sm, const uint32_t (&sf)[8][4],
                                                  int h, int t0, int p0) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    float o1[4][4] = {}, o2[4][4] = {};
#pragma unroll
    for (int n = 0; n < 4; ++n) {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const __half* b = &sm.c[(n * 8 + g) * kSsdLdc + s * 16 + 2 * t4];
            wy_mma(o1[n], sf[s], wy_ld32(b), wy_ld32(b + 8));
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kk = ks * 16;
            const uint32_t af[4] = {wy_ld32(&sm.xdt[(p0 + g) * kSsdLds + kk + 2 * t4]),
                                    wy_ld32(&sm.xdt[(p0 + g + 8) * kSsdLds + kk + 2 * t4]),
                                    wy_ld32(&sm.xdt[(p0 + g) * kSsdLds + kk + 8 + 2 * t4]),
                                    wy_ld32(&sm.xdt[(p0 + g + 8) * kSsdLds + kk + 8 + 2 * t4])};
            const __half* b = &sm.m[(n * 8 + g) * kSsdLds + kk + 2 * t4];
            wy_mma(o2[n], af, wy_ld32(b), wy_ld32(b + 8));
        }
    }
    const float d_val = a.d_skip[h];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int t = n * 8 + 2 * t4 + (e & 1), p = h * kSsdP + p0 + g + 8 * (e >> 1);
            const float x = a.conv[static_cast<int64_t>(t0 + t) * a.conv_dim + p];
            a.y_out[static_cast<int64_t>(t0 + t) * a.inner + p] = o1[n][e] * __expf(sm.cs[t]) + o2[n][e] + x * d_val;
        }
    }
}

// S = exp(cs_31) S + Xw^T B
static __device__ __forceinline__ void ssd_update(const SsdSmem& sm, float (&s)[16][4], int p0) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const float dec = __expf(sm.cs[kSsdQ - 1]);
    uint32_t af[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int kk = ks * 16;
        af[ks][0] = wy_ld32(&sm.xw[(p0 + g) * kSsdLds + kk + 2 * t4]);
        af[ks][1] = wy_ld32(&sm.xw[(p0 + g + 8) * kSsdLds + kk + 2 * t4]);
        af[ks][2] = wy_ld32(&sm.xw[(p0 + g) * kSsdLds + kk + 8 + 2 * t4]);
        af[ks][3] = wy_ld32(&sm.xw[(p0 + g + 8) * kSsdLds + kk + 8 + 2 * t4]);
    }
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) s[nt][e] *= dec;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const __half* b = &sm.bt[(nt * 8 + g) * kSsdLds + ks * 16 + 2 * t4];
            wy_mma(s[nt], af[ks], wy_ld32(b), wy_ld32(b + 8));
        }
    }
}

// One block per head, 4 warps of 16 state rows; the chunks run one after the other
static __global__ void __launch_bounds__(128) k_mamba_ssd(MambaScanArgs a) {
    __shared__ __align__(16) SsdSmem sm;
    const int h = blockIdx.x, g = h / (a.heads / a.groups);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, gl = lane >> 2, t4 = lane & 3;
    const int p0 = w * 16;
    float* st = a.state + static_cast<int64_t>(h * kSsdP + p0) * kSsdN;
    float s[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const float2 r0 = *reinterpret_cast<const float2*>(st + gl * kSsdN + nt * 8 + 2 * t4);
        const float2 r8 = *reinterpret_cast<const float2*>(st + (gl + 8) * kSsdN + nt * 8 + 2 * t4);
        s[nt][0] = r0.x;
        s[nt][1] = r0.y;
        s[nt][2] = r8.x;
        s[nt][3] = r8.y;
    }
    for (int t0 = 0; t0 < a.nb; t0 += kSsdQ) {
        ssd_gates(a, sm, h, t0);
        __syncthreads();
        ssd_load(a, sm, h, g, t0);
        __syncthreads();
        ssd_scores(sm);
        __syncthreads();
        uint32_t sf[8][4];
        wy_state_frags(s, sf);
        ssd_output(a, sm, sf, h, t0, p0);
        ssd_update(sm, s, p0);
        __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        *reinterpret_cast<float2*>(st + gl * kSsdN + nt * 8 + 2 * t4) = make_float2(s[nt][0], s[nt][1]);
        *reinterpret_cast<float2*>(st + (gl + 8) * kSsdN + nt * 8 + 2 * t4) = make_float2(s[nt][2], s[nt][3]);
    }
}

// The chunked kernel over the whole chunks of a prefill pass, as on HIP: Bolt reads 20K tokens 6.7% faster at the same
// likelihood (research/measurements/2026-12-24-cuda-mamba-ssd.md). TONA_MAMBA_SSD=0 runs the serial scan.
inline bool mamba_ssd_enabled() {
    static const bool on = tona::env::integer("TONA_MAMBA_SSD", 1) != 0;
    return on;
}

// The Mamba-2 scan of a prefill pass: the chunked kernel for the whole chunks (head size 64, state size 128), the
// serial scan for the rest
inline void launch_mamba_prefill_scan(MambaScanArgs a, cudaStream_t st) {
    int done = 0;
    if (mamba_ssd_enabled() && a.y_out && a.head_dim == kSsdP && a.state_size == kSsdN && a.nb >= kSsdQ) {
        MambaScanArgs w = a;
        w.nb = a.nb / kSsdQ * kSsdQ;
        k_mamba_ssd<<<a.heads, 128, 0, st>>>(w);
        done = w.nb;
    }
    if (done == a.nb) return;
    a.conv += static_cast<int64_t>(done) * a.conv_dim;
    a.dt_in += static_cast<int64_t>(done) * a.dt_stride;
    a.y_out = a.y_out ? a.y_out + static_cast<int64_t>(done) * a.inner : nullptr;
    a.nb -= done;
    launch_mamba_scan(a, true, st);
}

}  // namespace tona::cuda::kern
