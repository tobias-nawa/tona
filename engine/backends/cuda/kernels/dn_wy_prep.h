// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chunked WY/UT Gated DeltaNet prefill, part 1 of 2: the per-chunk preparation (BT = 32 tokens, head size 128).
//
//   L[t,s] = beta[t] * exp(G[t] - G[s]) * (k_t . k_s)                  for s < t   (G = cumulative log decay)
//   T = (I + L)^-1                                                    (exact FP32 block inverse)
//   W = T * (diag(beta * exp(G)) * K),  U = T * (diag(beta) * V)
//   M[t,s] = exp(G[t] - G[s]) * (q_t . k_s)                           for s <= t
//   Kt[k,t] = exp(G[31] - G[t]) * k_t[k]
// The scan (dn_wy_scan.h) turns these into Delta = U - W * S, O = (Q_dec * S + M * Delta) / sqrt(128) and
// S' = exp(G[31]) * S + Kt * Delta. Algorithm: Gated DeltaNet (arXiv:2412.06464) in the WY form of Yang et al.
// (arXiv:2406.06484); the same kernel pair exists for the HIP backend (qwen4exp/prefill_dn_wy.hip).
//
// Tensor core shape: mma.sync.aligned.m16n8k16 with f16 inputs and f32 accumulators, which needs sm_80 or higher
// (PTX ISA, "Matrix multiply-accumulate operation using mma instruction": the .f16 m16n8k16 form requires sm_80).
// Fragment layout of that shape with g = lane / 4 and t4 = lane % 4: A (16x16, row) holds (row g, k 2*t4 and 2*t4+1) in
// a0, (row g+8, same k) in a1, (row g, k+8) in a2, (row g+8, k+8) in a3; B (16x8, col) holds (k 2*t4 and 2*t4+1, col g)
// in b0 and (k+8, col g) in b1; C (16x8) holds (row g, col 2*t4 and 2*t4+1) in c0, c1 and (row g+8, same cols) in c2,
// c3. A C fragment of one product is therefore the A fragment of a product whose k index is the first one's column
// index (used for Delta). Shared memory use per block is 21.7 KB, below the 48 KB static limit and below the 99 KB per
// block that compute capability 8.6, 8.9 and 12.0 allow (CUDA programming guide, compute capabilities).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#include "backends/cuda/kernels/deltanet.h"

namespace tona::cuda::kern {

constexpr int kWyBt = 32;    // tokens per chunk
constexpr int kWyDim = 128;  // head size
constexpr int kWyLdk = 136;  // halves per row of a 128-wide tile (padding makes the fragment loads conflict free)
constexpr int kWyLdt = 40;   // halves per row of a 32-wide tile
constexpr int kWyLdf = 36;   // floats per row of the 32x32 FP32 tiles

struct DnWyArgs {
    const float* q;  // [nc * 32, k_heads, 128] normalized
    const float* k;
    const float* v;  // [nc * 32, v_heads, 128]
    const float* beta;
    const float* alpha;  // [nc * 32, v_heads]
    const float* dt_bias;
    const float* a_log;
    float* state;  // [v_heads, 128 (v), 128 (k)]
    float* out;    // [nc * 32, v_heads, 128]
    void* scratch;
    int nc, k_heads, v_heads;
};

// Scratch bytes for nc chunks: W, U^T, Kt (128 x 32 halves each), M (32 x 32 halves), G (32 floats) per head and chunk
inline size_t dn_wy_scratch_bytes(int v_heads, int nc) {
    constexpr size_t per_chunk =
        3 * kWyBt * kWyDim * sizeof(__half) + kWyBt * kWyBt * sizeof(__half) + kWyBt * sizeof(float);
    return static_cast<size_t>(v_heads) * static_cast<size_t>(nc) * per_chunk;
}

struct DnWyPtrs {
    __half* w;   // [v_heads][n_wy][128]
    __half* ut;  // [v_heads][128][n_wy]
    __half* kt;  // [v_heads][nc][128][32]
    __half* m;   // [v_heads][nc][32][32]
    float* g;    // [v_heads][n_wy]
};

static __device__ __forceinline__ DnWyPtrs dn_wy_ptrs(const DnWyArgs& a) {
    const size_t n_wy = static_cast<size_t>(a.nc) * kWyBt;
    const size_t wu = static_cast<size_t>(a.v_heads) * n_wy * kWyDim;
    __half* base = static_cast<__half*>(a.scratch);
    __half* m = base + 3 * wu;
    return {base, base + wu, base + 2 * wu, m,
            reinterpret_cast<float*>(m + static_cast<size_t>(a.v_heads) * a.nc * kWyBt * kWyBt)};
}

static __device__ __forceinline__ uint32_t wy_ld32(const __half* p) { return *reinterpret_cast<const uint32_t*>(p); }

static __device__ __forceinline__ uint32_t wy_pack(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static __device__ __forceinline__ void wy_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Tile of 32 tokens x 128 values (row stride `stride` floats from column col0) to f16 shared memory, 128 threads
static __device__ __forceinline__ void wy_load_tile(const float* src, int stride, __half* dst) {
    for (int it = 0; it < 8; ++it) {
        const int idx = threadIdx.x + it * 128;
        const int r = idx >> 5, c4 = (idx & 31) * 4;
        const float4 v = *reinterpret_cast<const float4*>(src + static_cast<int64_t>(r) * stride + c4);
        *reinterpret_cast<uint2*>(&dst[r * kWyLdk + c4]) = make_uint2(wy_pack(v.x, v.y), wy_pack(v.z, v.w));
    }
}

// 32x32 Gram tile A * B^T over the 128 values; warp w owns rows 16 * (w / 2) and columns 16 * (w % 2) (two n8 tiles)
static __device__ __forceinline__ void wy_gram(const __half* A, const __half* B, float (&acc)[2][4]) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t4 = lane & 3;
    const int m0 = (w >> 1) * 16, n0 = (w & 1) * 16;
#pragma unroll
    for (int kk = 0; kk < kWyDim; kk += 16) {
        uint32_t a[4] = {wy_ld32(&A[(m0 + g) * kWyLdk + kk + 2 * t4]), wy_ld32(&A[(m0 + g + 8) * kWyLdk + kk + 2 * t4]),
                         wy_ld32(&A[(m0 + g) * kWyLdk + kk + 8 + 2 * t4]),
                         wy_ld32(&A[(m0 + g + 8) * kWyLdk + kk + 8 + 2 * t4])};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const __half* b = &B[(n0 + nt * 8 + g) * kWyLdk + kk + 2 * t4];
            wy_mma(acc[nt], a, wy_ld32(b), wy_ld32(b + 8));
        }
    }
}

struct WyPrepSmem {
    __half ks[kWyBt * kWyLdk];
    union {
        __half qs[kWyBt * kWyLdk];
        struct {
            float lm[kWyBt * kWyLdf];
            float tm[kWyBt * kWyLdf];
        } tr;
        struct {
            __half ts[kWyBt * kWyLdt];
            __half xt[kWyDim * kWyLdt];
        } mm;
    } u;
    float beta[kWyBt], g[kWyBt];
};

// Cumulative log decay of the chunk's 32 tokens (inclusive scan in the first warp), beta, and G to global
static __device__ __forceinline__ void wy_prep_gates(const DnWyArgs& a, const DnWyPtrs& p, WyPrepSmem& sm, int c,
                                                     int j) {
    const int tid = threadIdx.x, t0 = c * kWyBt;
    if (tid >= kWyBt) return;
    const int64_t at = static_cast<int64_t>(t0 + tid) * a.v_heads + j;
    float g = dn_softplus(a.alpha[at] + a.dt_bias[j]) * a.a_log[j];
#pragma unroll
    for (int off = 1; off < kWyBt; off <<= 1) {
        const float up = __shfl_up_sync(0xFFFFFFFFu, g, off);
        if (tid >= off) g += up;
    }
    sm.beta[tid] = dn_sigmoid(a.beta[at]);
    sm.g[tid] = g;
    p.g[static_cast<int64_t>(j) * a.nc * kWyBt + t0 + tid] = g;
}

// Exact FP32 inverse of the unit lower triangular I + L (32x32) as 2x2 blocks: the two diagonal 16x16 blocks by forward
// substitution in two warps, the lower block as -(T11 * L10) * T00. The result replaces nothing: it goes to tm.
static __device__ __forceinline__ void wy_schur_inv32(const float* lm, float* tm) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    if (wave < 2 && lane < 16) {
        const int b = wave * 16, s = b + lane;
        for (int t = 0; t < 16; ++t) tm[(b + t) * kWyLdf + s] = t == lane ? 1.0f : 0.0f;
        for (int t = 1; t < 16; ++t) {
            if (lane < t) {
                float acc = lm[(b + t) * kWyLdf + s];
                for (int k = lane + 1; k < t; ++k) acc += lm[(b + t) * kWyLdf + b + k] * tm[(b + k) * kWyLdf + s];
                tm[(b + t) * kWyLdf + s] = -acc;
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < 256; idx += 128) {
        const int r = idx >> 4, c = idx & 15;
        float acc = 0;
        for (int k = 0; k <= r; ++k) acc += tm[(16 + r) * kWyLdf + 16 + k] * lm[(16 + k) * kWyLdf + c];
        tm[r * kWyLdf + 16 + c] = acc;
    }
    __syncthreads();
    float t10[2];
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 128, r = idx >> 4, c = idx & 15;
        float acc = 0;
        for (int k = c; k < 16; ++k) acc += tm[r * kWyLdf + 16 + k] * tm[k * kWyLdf + c];
        t10[it] = -acc;
    }
    __syncthreads();
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 128, r = idx >> 4, c = idx & 15;
        tm[(16 + r) * kWyLdf + c] = t10[it];
        tm[r * kWyLdf + 16 + c] = 0.0f;
    }
}

// Kt[k][t] = exp(G[31] - G[t]) * K[t][k] to global through the transposed tile xt
static __device__ __forceinline__ void wy_store_kt(WyPrepSmem& sm, __half* dst) {
    const float glast = sm.g[kWyBt - 1];
    for (int idx = threadIdx.x; idx < kWyBt * kWyDim; idx += 128) {
        const int t = idx & 31, d = idx >> 5;
        sm.u.mm.xt[d * kWyLdt + t] = __float2half(__half2float(sm.ks[t * kWyLdk + d]) * __expf(glast - sm.g[t]));
    }
    __syncthreads();
    for (int it = 0; it < 4; ++it) {
        const int idx = threadIdx.x + it * 128, d = idx >> 2, c8 = (idx & 3) * 8;
        *reinterpret_cast<uint4*>(&dst[d * kWyBt + c8]) = *reinterpret_cast<const uint4*>(&sm.u.mm.xt[d * kWyLdt + c8]);
    }
    __syncthreads();
}

// dst[t][d] = sum_s T[t][s] * Xt[d][s] (W): warp w owns rows 16 * (w / 2) and 64 columns from 64 * (w % 2)
static __device__ __forceinline__ void wy_mul_w(const __half* ts, const __half* xt, __half* dst) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t4 = lane & 3;
    const int m0 = (w >> 1) * 16, nb = (w & 1) * 8;
    float acc[8][4] = {};
#pragma unroll
    for (int kk = 0; kk < kWyBt; kk += 16) {
        uint32_t a[4] = {
            wy_ld32(&ts[(m0 + g) * kWyLdt + kk + 2 * t4]), wy_ld32(&ts[(m0 + g + 8) * kWyLdt + kk + 2 * t4]),
            wy_ld32(&ts[(m0 + g) * kWyLdt + kk + 8 + 2 * t4]), wy_ld32(&ts[(m0 + g + 8) * kWyLdt + kk + 8 + 2 * t4])};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const __half* b = &xt[((nb + nt) * 8 + g) * kWyLdt + kk + 2 * t4];
            wy_mma(acc[nt], a, wy_ld32(b), wy_ld32(b + 8));
        }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = (nb + nt) * 8 + 2 * t4;
        *reinterpret_cast<uint32_t*>(&dst[(m0 + g) * kWyDim + d]) = wy_pack(acc[nt][0], acc[nt][1]);
        *reinterpret_cast<uint32_t*>(&dst[(m0 + g + 8) * kWyDim + d]) = wy_pack(acc[nt][2], acc[nt][3]);
    }
}

// dst[v][t] = sum_s Xv[v][s] * T[t][s] (U transposed, row stride n_wy): warp w owns the v tiles 2w and 2w + 1
static __device__ __forceinline__ void wy_mul_ut(const __half* xv, const __half* ts, __half* dst, int n_wy) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t4 = lane & 3;
    float acc[2][4][4] = {};
#pragma unroll
    for (int kk = 0; kk < kWyBt; kk += 16) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int m0 = (2 * w + mi) * 16;
            uint32_t a[4] = {wy_ld32(&xv[(m0 + g) * kWyLdt + kk + 2 * t4]),
                             wy_ld32(&xv[(m0 + g + 8) * kWyLdt + kk + 2 * t4]),
                             wy_ld32(&xv[(m0 + g) * kWyLdt + kk + 8 + 2 * t4]),
                             wy_ld32(&xv[(m0 + g + 8) * kWyLdt + kk + 8 + 2 * t4])};
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const __half* b = &ts[(nt * 8 + g) * kWyLdt + kk + 2 * t4];
                wy_mma(acc[mi][nt], a, wy_ld32(b), wy_ld32(b + 8));
            }
        }
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int v = (2 * w + mi) * 16 + g, t = nt * 8 + 2 * t4;
            *reinterpret_cast<uint32_t*>(&dst[static_cast<int64_t>(v) * n_wy + t]) =
                wy_pack(acc[mi][nt][0], acc[mi][nt][1]);
            *reinterpret_cast<uint32_t*>(&dst[static_cast<int64_t>(v + 8) * n_wy + t]) =
                wy_pack(acc[mi][nt][2], acc[mi][nt][3]);
        }
    }
}

// M and L from the two Gram tiles (before the shared memory union is reused)
static __device__ __forceinline__ void wy_store_m_l(const float (&qk)[2][4], const float (&kk)[2][4], WyPrepSmem& sm,
                                                    __half* mdst) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t4 = lane & 3;
    const int m0 = (w >> 1) * 16, n0 = (w & 1) * 16;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = m0 + g + 8 * h, s = n0 + nt * 8 + 2 * t4;
            float m2[2], l2[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float dec = __expf(sm.g[t] - sm.g[s + e]);
                m2[e] = s + e <= t ? dec * qk[nt][2 * h + e] : 0.0f;
                l2[e] = s + e < t ? sm.beta[t] * dec * kk[nt][2 * h + e] : 0.0f;
                sm.u.tr.lm[t * kWyLdf + s + e] = l2[e];
            }
            *reinterpret_cast<uint32_t*>(&mdst[t * kWyBt + s]) = wy_pack(m2[0], m2[1]);
        }
    }
}

// Per (V head j, chunk c): M, W, U^T, Kt and G to the scratch. blockIdx.x = j, blockIdx.y = c
static __global__ void __launch_bounds__(128, 4) k_dn_wy_prep(DnWyArgs a) {
    __shared__ __align__(16) WyPrepSmem sm;
    const int j = blockIdx.x, c = blockIdx.y, kh = j % a.k_heads, t0 = c * kWyBt, tid = threadIdx.x;
    const DnWyPtrs p = dn_wy_ptrs(a);
    const size_t n_wy = static_cast<size_t>(a.nc) * kWyBt;
    wy_prep_gates(a, p, sm, c, j);
    const int64_t qk_off = (static_cast<int64_t>(t0) * a.k_heads + kh) * kWyDim;
    wy_load_tile(a.k + qk_off, a.k_heads * kWyDim, sm.ks);
    wy_load_tile(a.q + qk_off, a.k_heads * kWyDim, sm.u.qs);
    __syncthreads();
    float qk[2][4] = {}, kk[2][4] = {};
    wy_gram(sm.u.qs, sm.ks, qk);
    wy_gram(sm.ks, sm.ks, kk);
    __syncthreads();
    wy_store_m_l(qk, kk, sm, p.m + (static_cast<int64_t>(j) * a.nc + c) * kWyBt * kWyBt);
    __syncthreads();
    wy_schur_inv32(sm.u.tr.lm, sm.u.tr.tm);
    __syncthreads();
    for (int idx = tid; idx < kWyBt * kWyBt; idx += 128)
        sm.u.mm.ts[(idx >> 5) * kWyLdt + (idx & 31)] = __float2half(sm.u.tr.tm[(idx >> 5) * kWyLdf + (idx & 31)]);
    __syncthreads();
    wy_store_kt(sm, p.kt + (static_cast<int64_t>(j) * a.nc + c) * kWyDim * kWyBt);
    for (int idx = tid; idx < kWyBt * kWyDim; idx += 128) {
        const int t = idx & 31, d = idx >> 5;
        sm.u.mm.xt[d * kWyLdt + t] = __float2half(__half2float(sm.ks[t * kWyLdk + d]) * sm.beta[t] * __expf(sm.g[t]));
    }
    __syncthreads();
    wy_mul_w(sm.u.mm.ts, sm.u.mm.xt, p.w + (static_cast<int64_t>(j) * n_wy + t0) * kWyDim);
    __syncthreads();
    const float* vsrc = a.v + (static_cast<int64_t>(t0) * a.v_heads + j) * kWyDim;
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128, t = idx >> 5, d4 = (idx & 31) * 4;
        const float4 v = *reinterpret_cast<const float4*>(vsrc + static_cast<int64_t>(t) * a.v_heads * kWyDim + d4);
        const float bt = sm.beta[t];
        sm.u.mm.xt[(d4 + 0) * kWyLdt + t] = __float2half(v.x * bt);
        sm.u.mm.xt[(d4 + 1) * kWyLdt + t] = __float2half(v.y * bt);
        sm.u.mm.xt[(d4 + 2) * kWyLdt + t] = __float2half(v.z * bt);
        sm.u.mm.xt[(d4 + 3) * kWyLdt + t] = __float2half(v.w * bt);
    }
    __syncthreads();
    wy_mul_ut(sm.u.mm.xt, sm.u.mm.ts, p.ut + static_cast<int64_t>(j) * kWyDim * n_wy + t0, static_cast<int>(n_wy));
}

}  // namespace tona::cuda::kern
