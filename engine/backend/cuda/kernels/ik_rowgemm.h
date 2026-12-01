// Float GEMM for the small matrices of the wide passes (the router, and the BF16 projections of the relative bias, the
// sink and the convolution gates: a few hundred rows against thousands of tokens): y[t][r] = sum_k w[r][k] x[t][k],
// SIMT with float sums. A block takes 128 rows and 8 tokens (or 64 rows and 16); the rows and the inputs go through
// shared memory in chunks of 64 values, so every weight row is read once per 8 tokens instead of once per token (the
// narrow matvec reads it per token). The sums are in another order than the narrow kernels': a wide pass differs from
// them in the last bits.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "backend/cuda/kernels/flash_attn_tc.h"

namespace tona::cuda {

constexpr int kIkRowTok = 8, kIkRowK = 64, kIkRowStride = kIkRowK + 4, kIkRowRows = 128;

struct IkRowShape {
    int d, rows, n_tok;
};

// Partial sums of a split-K launch: blockIdx.z sums its own range of k and writes it here, k_ik_rowgemm_sum adds the
// parts in order. Launches run one after another on the stream, so one buffer serves all of them.
constexpr int64_t kIkRowPartFloats = 4 << 20;
static __device__ float g_ik_row_part[kIkRowPartFloats];

inline bool ik_rowgemm_supported(int d) { return d % kIkRowK == 0; }

// 8 weights of a row from global memory to shared floats
template <bool Bf16>
__device__ __forceinline__ void ik_row_load(const void* w, int64_t at, float* dst) {
    if constexpr (Bf16) {
        const uint4 v = *reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(w) + at);
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
        for (int j = 0; j < 4; ++j) {
            dst[2 * j] = __uint_as_float(u[j] << 16);
            dst[2 * j + 1] = __uint_as_float(u[j] & 0xFFFF0000u);
        }
    } else {
        const float4* p = reinterpret_cast<const float4*>(static_cast<const float*>(w) + at);
        *reinterpret_cast<float4*>(dst) = p[0];
        *reinterpret_cast<float4*>(dst + 4) = p[1];
    }
}

// grid (ceil(rows / (128 / SPLIT)), ceil(n_tok / (8 SPLIT))), 128 threads: SPLIT = 2 for matrices of up to 64 rows (two
// groups of 64 threads take 8 tokens each, no thread idles)
template <bool Bf16, int SPLIT>
static __global__ void k_ik_rowgemm(const void* w, const float* x, float* y, IkRowShape sh) {
    const int kt = sh.d / kIkRowK / gridDim.z;  // k tiles per split
    if (gridDim.z > 1) y = g_ik_row_part + (int64_t)blockIdx.z * sh.n_tok * sh.rows;
    constexpr int kRows = kIkRowRows / SPLIT, kToks = kIkRowTok * SPLIT;
    __shared__ __align__(16) float w_s[kRows * kIkRowStride];
    __shared__ __align__(16) float x_s[kToks * kIkRowK];
    const int r0 = blockIdx.x * kRows, t0 = blockIdx.y * kToks, r = threadIdx.x % kRows, tg = threadIdx.x / kRows;
    float acc[kIkRowTok] = {};
    for (int k0 = blockIdx.z * kt * kIkRowK; k0 < (blockIdx.z + 1) * kt * kIkRowK; k0 += kIkRowK) {
        for (int i = threadIdx.x; i < kRows * (kIkRowK / 8); i += blockDim.x) {
            const int row = i / (kIkRowK / 8), c8 = (i % (kIkRowK / 8)) * 8;
            float* dst = &w_s[row * kIkRowStride + c8];
            if (r0 + row < sh.rows)
                ik_row_load<Bf16>(w, (int64_t)(r0 + row) * sh.d + k0 + c8, dst);
            else
                *reinterpret_cast<float4*>(dst) = *reinterpret_cast<float4*>(dst + 4) = float4{0, 0, 0, 0};
        }
        for (int i = threadIdx.x; i < kToks * (kIkRowK / 4); i += blockDim.x) {
            const int t = i / (kIkRowK / 4), c4 = (i % (kIkRowK / 4)) * 4;
            float4 v{0, 0, 0, 0};
            if (t0 + t < sh.n_tok) v = *reinterpret_cast<const float4*>(x + (int64_t)(t0 + t) * sh.d + k0 + c4);
            *reinterpret_cast<float4*>(&x_s[t * kIkRowK + c4]) = v;
        }
        __syncthreads();
        for (int k = 0; k < kIkRowK; k += 4) {
            const float4 wv = *reinterpret_cast<const float4*>(&w_s[r * kIkRowStride + k]);
#pragma unroll
            for (int t = 0; t < kIkRowTok; ++t) {
                const float4 xv = *reinterpret_cast<const float4*>(&x_s[(tg * kIkRowTok + t) * kIkRowK + k]);
                acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
            }
        }
        __syncthreads();
    }
    if (r0 + r >= sh.rows) return;
    for (int t = 0; t < kIkRowTok; ++t) {
        const int tok = t0 + tg * kIkRowTok + t;
        if (tok < sh.n_tok) y[(int64_t)tok * sh.rows + r0 + r] = acc[t];
    }
}

// Tensor-core variant: the BF16 mma multiplies the weights and the inputs split into three BF16 parts (x = xh + xm +
// xl, 24 bits of mantissa together), the sums are F32. A block takes 64 rows and 64 tokens, K in chunks of 64; every
// warp owns 16 rows and all 64 tokens. BF16 weights are exact (3 mma per tile), F32 weights are split in two parts (5
// mma).
constexpr int kIkRtRows = 64, kIkRtTok = 64, kIkRtStride = kIkRowK + 8;  // the pad keeps ldmatrix conflict free

struct IkRowRtSmem {
    __nv_bfloat16 wh[kIkRtRows * kIkRtStride], wl[kIkRtRows * kIkRtStride];
    __nv_bfloat16 xh[kIkRtTok * kIkRtStride], xm[kIkRtTok * kIkRtStride], xl[kIkRtTok * kIkRtStride];
};

__device__ __forceinline__ uint32_t ik_bf2(float a, float b, uint32_t* lo) {
    const __nv_bfloat16 ha = __float2bfloat16_rn(a), hb = __float2bfloat16_rn(b);
    const __nv_bfloat162 h = __halves2bfloat162(ha, hb);
    if (lo) {
        const __nv_bfloat162 l = __floats2bfloat162_rn(a - __bfloat162float(ha), b - __bfloat162float(hb));
        *lo = *reinterpret_cast<const uint32_t*>(&l);
    }
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void ik_mma_bf16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// 8 values of a row of F32 (or BF16) to the shared high and low parts
template <bool Bf16>
__device__ __forceinline__ void ik_tc_put8(const void* src, bool valid, __nv_bfloat16* hi, __nv_bfloat16* lo) {
    uint4 h{0, 0, 0, 0}, l{0, 0, 0, 0};
    if (valid) {
        if constexpr (Bf16) {
            h = *reinterpret_cast<const uint4*>(src);
        } else {
            const float4* p = reinterpret_cast<const float4*>(src);
            const float4 a = p[0], b = p[1];
            h.x = ik_bf2(a.x, a.y, &l.x), h.y = ik_bf2(a.z, a.w, &l.y), h.z = ik_bf2(b.x, b.y, &l.z),
            h.w = ik_bf2(b.z, b.w, &l.w);
        }
    }
    *reinterpret_cast<uint4*>(hi) = h;
    if (lo) *reinterpret_cast<uint4*>(lo) = l;
}

// 8 float inputs to three BF16 parts (24 bits of mantissa together)
__device__ __forceinline__ void ik_tc_put_x(const float* src, bool valid, __nv_bfloat16* hi, __nv_bfloat16* mid,
                                            __nv_bfloat16* lo) {
    uint4 h{0, 0, 0, 0}, m{0, 0, 0, 0}, l{0, 0, 0, 0};
    if (valid) {
        const float4* p = reinterpret_cast<const float4*>(src);
        const float4 a = p[0], b = p[1];
        const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        uint32_t ph[4], pm[4], pl[4];
        for (int j = 0; j < 4; ++j) {
            const __nv_bfloat16 h0 = __float2bfloat16_rn(v[2 * j]), h1 = __float2bfloat16_rn(v[2 * j + 1]);
            const float r0 = v[2 * j] - __bfloat162float(h0), r1 = v[2 * j + 1] - __bfloat162float(h1);
            const __nv_bfloat16 m0 = __float2bfloat16_rn(r0), m1 = __float2bfloat16_rn(r1);
            const __nv_bfloat162 hh = __halves2bfloat162(h0, h1), mm = __halves2bfloat162(m0, m1),
                                 ll = __floats2bfloat162_rn(r0 - __bfloat162float(m0), r1 - __bfloat162float(m1));
            ph[j] = *reinterpret_cast<const uint32_t*>(&hh), pm[j] = *reinterpret_cast<const uint32_t*>(&mm),
            pl[j] = *reinterpret_cast<const uint32_t*>(&ll);
        }
        h = {ph[0], ph[1], ph[2], ph[3]}, m = {pm[0], pm[1], pm[2], pm[3]}, l = {pl[0], pl[1], pl[2], pl[3]};
    }
    *reinterpret_cast<uint4*>(hi) = h, *reinterpret_cast<uint4*>(mid) = m, *reinterpret_cast<uint4*>(lo) = l;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// The 64 x 64 x 64 product of one chunk: warp w multiplies its 16 rows against all 64 tokens
template <bool Bf16>
__device__ __forceinline__ void ik_rt_mma(const IkRowRtSmem& s, float (&acc)[8][4]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int ks = 0; ks < kIkRowK; ks += 16) {
        uint32_t ah[4], al[4];
        const int ar = warp * 16 + (lane & 15), ac = ks + ((lane >> 4) << 3);
        kern::tc_ldm_x4(ah, kern::tc_smem_u32(&s.wh[ar * kIkRtStride + ac]));
        if constexpr (!Bf16) kern::tc_ldm_x4(al, kern::tc_smem_u32(&s.wl[ar * kIkRtStride + ac]));
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            uint32_t bh[2], bm[2], bl[2];
            const int br = nt * 8 + (lane & 7), bc = ks + (((lane >> 3) & 1) << 3);
            kern::tc_ldm_x2(bh, kern::tc_smem_u32(&s.xh[br * kIkRtStride + bc]));
            kern::tc_ldm_x2(bm, kern::tc_smem_u32(&s.xm[br * kIkRtStride + bc]));
            kern::tc_ldm_x2(bl, kern::tc_smem_u32(&s.xl[br * kIkRtStride + bc]));
            ik_mma_bf16(acc[nt], ah, bl);
            ik_mma_bf16(acc[nt], ah, bm);
            ik_mma_bf16(acc[nt], ah, bh);
            if constexpr (!Bf16) {
                ik_mma_bf16(acc[nt], al, bm);
                ik_mma_bf16(acc[nt], al, bh);
            }
        }
    }
}

#endif

struct IkRtOrigin {
    int r0, t0;
};

__device__ __forceinline__ void ik_rt_store(const float (&acc)[8][4], float* y, const IkRowShape& sh, IkRtOrigin o) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = o.r0 + warp * 16 + (lane >> 2) + ((j >> 1) << 3),
                      tok = o.t0 + nt * 8 + (lane & 3) * 2 + (j & 1);
            if (row < sh.rows && tok < sh.n_tok) y[(int64_t)tok * sh.rows + row] = acc[nt][j];
        }
}

// grid (ceil(rows / 64), ceil(n_tok / 64), parts), 128 threads
template <bool Bf16>
static __global__ void __launch_bounds__(128) k_ik_rowgemm_tc(const void* w, const float* x, float* y, IkRowShape sh) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) IkRowRtSmem s;
    const int kt = sh.d / kIkRowK / gridDim.z;  // k tiles per split
    if (gridDim.z > 1) y = g_ik_row_part + (int64_t)blockIdx.z * sh.n_tok * sh.rows;
    const int r0 = blockIdx.x * kIkRtRows, t0 = blockIdx.y * kIkRtTok;
    float acc[8][4] = {};
    for (int k0 = blockIdx.z * kt * kIkRowK; k0 < (blockIdx.z + 1) * kt * kIkRowK; k0 += kIkRowK) {
        for (int i = threadIdx.x; i < kIkRtRows * 8; i += 128) {
            const int row = i >> 3, c8 = (i & 7) * 8, at = row * kIkRtStride + c8;
            const bool ok = r0 + row < sh.rows;
            const int64_t off = (int64_t)(r0 + row) * sh.d + k0 + c8;
            const void* src = Bf16 ? static_cast<const void*>(static_cast<const __nv_bfloat16*>(w) + off)
                                   : static_cast<const void*>(static_cast<const float*>(w) + off);
            ik_tc_put8<Bf16>(src, ok, &s.wh[at], Bf16 ? nullptr : &s.wl[at]);
        }
        for (int i = threadIdx.x; i < kIkRtTok * 8; i += 128) {
            const int t = i >> 3, c8 = (i & 7) * 8, at = t * kIkRtStride + c8;
            ik_tc_put_x(x + (int64_t)(t0 + t) * sh.d + k0 + c8, t0 + t < sh.n_tok, &s.xh[at], &s.xm[at], &s.xl[at]);
        }
        __syncthreads();
        ik_rt_mma<Bf16>(s, acc);
        __syncthreads();
    }
    ik_rt_store(acc, y, sh, {r0, t0});
#else
    (void)w, (void)x, (void)y, (void)sh;
#endif
}

static __global__ void k_ik_rowgemm_sum(float* y, int64_t n, int parts) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = g_ik_row_part[i];
    for (int z = 1; z < parts; ++z) a += g_ik_row_part[z * n + i];
    y[i] = a;
}

// Number of k ranges: a grid under two waves of blocks leaves SMs idle while every block walks all of k, so k is cut
// (into parts of whole 64-value tiles that divide it evenly) until there are about two blocks per SM
inline int ik_rowgemm_splits(int blocks, const IkRowShape& sh) {
    static const int sms = [] {
        int dev = 0, n = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        return n;
    }();
    const int tiles = sh.d / kIkRowK;
    int best = 1;
    for (int z = 2; z <= 8; ++z)
        if (tiles % z == 0 && blocks * (z - 1) < 2 * sms && (int64_t)z * sh.n_tok * sh.rows <= kIkRowPartFloats)
            best = z;
    return best;
}

inline void ik_rowgemm_sum_parts(float* y, const IkRowShape& sh, int parts, cudaStream_t s) {
    if (parts <= 1) return;
    const int64_t n = (int64_t)sh.n_tok * sh.rows;
    k_ik_rowgemm_sum<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(y, n, parts);
}

template <bool Bf16>
inline void launch_ik_rowgemm(const void* w, const float* x, float* y, IkRowShape sh, cudaStream_t s) {
    // The BF16 matrices of up to 64 rows (the per-head ones) stay SIMT: on the tensor cores they moved the output of
    // the model by +0.19 nats (research/measurements/2026-11-30-inkling-cuda-forward.md, lever 3), the others by 0.00
    if (!(Bf16 && sh.rows <= 64)) {
        const int bx = (sh.rows + kIkRtRows - 1) / kIkRtRows, by = (sh.n_tok + kIkRtTok - 1) / kIkRtTok;
        const int parts = ik_rowgemm_splits(bx * by, sh);
        k_ik_rowgemm_tc<Bf16><<<dim3(bx, by, parts), 128, 0, s>>>(w, x, y, sh);
        ik_rowgemm_sum_parts(y, sh, parts, s);
        return;
    }
    const bool narrow_rows = sh.rows <= kIkRowRows / 2;
    const int bx = narrow_rows ? (sh.rows + 63) / 64 : (sh.rows + kIkRowRows - 1) / kIkRowRows;
    const int by =
        narrow_rows ? (sh.n_tok + 2 * kIkRowTok - 1) / (2 * kIkRowTok) : (sh.n_tok + kIkRowTok - 1) / kIkRowTok;
    const int parts = ik_rowgemm_splits(bx * by, sh);
    const dim3 grid(bx, by, parts);
    if (narrow_rows)
        k_ik_rowgemm<Bf16, 2><<<grid, 128, 0, s>>>(w, x, y, sh);
    else
        k_ik_rowgemm<Bf16, 1><<<grid, 128, 0, s>>>(w, x, y, sh);
    ik_rowgemm_sum_parts(y, sh, parts, s);
}

}  // namespace tona::cuda
