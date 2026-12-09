// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Device kernels for the CUDA Granite Docling V2 SigLIP2 vision encoder, pixel-shuffle connector, DeepStack mergers,
// and optional density router (included by vision.cu).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/models/granite_docling/vision_cuda.h"

namespace tona::cuda::granite_docling {

enum class VitEpilogue : int { None = 0, AddResidual = 1, GeluTanh = 2, GeluExact = 3 };

struct VitGemmArgs {
    const float* x;     // [M, K]
    const void* w;      // [N, K] (float* or __half*)
    const float* bias;  // optional [N]
    float* y;           // [M, N] (read-modify-write when AddResidual)
    int M, N, K;
    VitEpilogue ep;
};

struct VitLinearOp {
    const VitWeight& w;
    const float* bias = nullptr;
    VitEpilogue ep = VitEpilogue::None;
};

struct VitLnArgs {
    const float* x;
    const float* w;
    const float* b;
    float* y;
    int d;
    float eps;
};

struct VitMhaArgs {
    const float* q;
    const float* k;
    const float* v;
    float* out;
    int n_tok, n_head, hd;
    float scale;
};

struct ShuffleArgs {
    const float* src;
    float* dst;
    int gh, gw, d, scale;
};

__device__ __forceinline__ float apply_vit_epilogue(float v, float prev, VitEpilogue ep) {
    if (ep == VitEpilogue::AddResidual) return prev + v;
    if (ep == VitEpilogue::GeluTanh)
        return 0.5f * v * (1.0f + tanhf(0.79788456080286535588f * v * (1.0f + 0.044715f * v * v)));
    if (ep == VitEpilogue::GeluExact) return 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    return v;
}

template <bool IsF32>
__device__ __forceinline__ float load_vit_w(const void* w, int64_t idx) {
    if constexpr (IsF32)
        return static_cast<const float*>(w)[idx];
    else
        return __half2float(static_cast<const __half*>(w)[idx]);
}

template <bool IsF32>
__device__ __forceinline__ float load_tile_elem(const void* p, int row, int col, int lim_r, int lim_c) {
    if (row >= lim_r || col >= lim_c) return 0.0f;
    return load_vit_w<IsF32>(p, static_cast<int64_t>(row) * lim_c + col);
}

__device__ __forceinline__ void store_vit_tile(const VitGemmArgs& a, int r0, int c0, const float acc[2][2]) {
    for (int dr = 0; dr < 2; ++dr) {
        const int r = r0 + dr;
        if (r >= a.M) continue;
        for (int dc = 0; dc < 2; ++dc) {
            const int c = c0 + dc;
            if (c >= a.N) continue;
            const int64_t idx = static_cast<int64_t>(r) * a.N + c;
            const float v = acc[dr][dc] + (a.bias ? a.bias[c] : 0.0f);
            const float prev = a.ep == VitEpilogue::AddResidual ? a.y[idx] : 0.0f;
            a.y[idx] = apply_vit_epilogue(v, prev, a.ep);
        }
    }
}

// 32x32 output tile with 16x16 threads (2x2 per thread): handles arbitrary M, N, K (including K=4304, K=12288, M=1).
template <bool IsF32>
static __global__ void __launch_bounds__(256) k_gd_vit_gemm(VitGemmArgs a) {
    constexpr int BM = 32, BN = 32, BK = 16;
    __shared__ float As[BM][BK + 1];
    __shared__ float Bs[BN][BK + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int m0 = static_cast<int>(blockIdx.y) * BM, n0 = static_cast<int>(blockIdx.x) * BN;
    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    for (int k0 = 0; k0 < a.K; k0 += BK) {
        const int kk = k0 + tx;
        As[ty][tx] = load_tile_elem<true>(a.x, m0 + ty, kk, a.M, a.K);
        As[ty + 16][tx] = load_tile_elem<true>(a.x, m0 + ty + 16, kk, a.M, a.K);
        Bs[ty][tx] = load_tile_elem<IsF32>(a.w, n0 + ty, kk, a.N, a.K);
        Bs[ty + 16][tx] = load_tile_elem<IsF32>(a.w, n0 + ty + 16, kk, a.N, a.K);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float a0 = As[ty * 2][k], a1 = As[ty * 2 + 1][k];
            const float b0 = Bs[tx * 2][k], b1 = Bs[tx * 2 + 1][k];
            acc[0][0] = fmaf(a0, b0, acc[0][0]);
            acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]);
            acc[1][1] = fmaf(a1, b1, acc[1][1]);
        }
        __syncthreads();
    }
    store_vit_tile(a, m0 + ty * 2, n0 + tx * 2, acc);
}

inline void launch_vit_gemm(const float* x, float* y, int M, const VitLinearOp& op, cudaStream_t st) {
    const dim3 blk(16, 16);
    const dim3 grd(static_cast<unsigned>((op.w.out + 31) / 32), static_cast<unsigned>((M + 31) / 32));
    const VitGemmArgs args{x, op.w.ptr, op.bias, y, M, op.w.out, op.w.in, op.ep};
    if (op.w.is_f32)
        k_gd_vit_gemm<true><<<grd, blk, 0, st>>>(args);
    else
        k_gd_vit_gemm<false><<<grd, blk, 0, st>>>(args);
}

static __global__ void __launch_bounds__(256) k_gd_vit_layernorm(VitLnArgs a) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const float* xr = a.x + static_cast<int64_t>(row) * a.d;
    float* yr = a.y + static_cast<int64_t>(row) * a.d;
    __shared__ float sm[8];
    float s = 0.0f;
    for (int i = tid; i < a.d; i += 256) s += xr[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    if ((tid & 31) == 0) sm[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm[w];
        sm[0] = tot / static_cast<float>(a.d);
    }
    __syncthreads();
    const float mean = sm[0];
    __syncthreads();
    float v = 0.0f;
    for (int i = tid; i < a.d; i += 256) {
        const float df = xr[i] - mean;
        v += df * df;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    if ((tid & 31) == 0) sm[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm[w];
        sm[0] = rsqrtf(tot / static_cast<float>(a.d) + a.eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < a.d; i += 256) yr[i] = (xr[i] - mean) * inv * a.w[i] + a.b[i];
}

static __global__ void __launch_bounds__(128) k_gd_vit_mha(VitMhaArgs a) {
    const int qi = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const int d = a.n_head * a.hd, h_off = h * a.hd;
    const float* qp = a.q + static_cast<int64_t>(qi) * d + h_off;
    const float q0 = tid < a.hd ? qp[tid] * a.scale : 0.0f;
    const float q1 = tid + 128 < a.hd ? qp[tid + 128] * a.scale : 0.0f;
    float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f;
    __shared__ float sm[4];
    for (int kj = 0; kj < a.n_tok; ++kj) {
        const float* kp = a.k + static_cast<int64_t>(kj) * d + h_off;
        const float* vp = a.v + static_cast<int64_t>(kj) * d + h_off;
        float dot = (tid < a.hd ? q0 * kp[tid] : 0.0f) + (tid + 128 < a.hd ? q1 * kp[tid + 128] : 0.0f);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
        if ((tid & 31) == 0) sm[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0) sm[0] = sm[0] + sm[1] + sm[2] + sm[3];
        __syncthreads();
        const float s = sm[0];
        __syncthreads();
        const float mn = fmaxf(m, s);
        const float al = l > 0.0f ? expf(m - mn) : 0.0f;
        const float p = expf(s - mn);
        if (tid < a.hd) a0 = a0 * al + p * vp[tid];
        if (tid + 128 < a.hd) a1 = a1 * al + p * vp[tid + 128];
        l = l * al + p;
        m = mn;
    }
    const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
    float* op = a.out + static_cast<int64_t>(qi) * d + h_off;
    if (tid < a.hd) op[tid] = a0 * inv_l;
    if (tid + 128 < a.hd) op[tid + 128] = a1 * inv_l;
}

static __global__ void k_gd_vit_add_inplace(float* x, const float* y, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

static __global__ void k_gd_vit_gelu_exact_inplace(float* x, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    }
}

static __global__ void k_gd_vit_pixel_shuffle(ShuffleArgs a) {
    const int out_h = a.gh / a.scale, out_w = a.gw / a.scale;
    const int64_t out_d = static_cast<int64_t>(a.d) * a.scale * a.scale;
    const int64_t total = static_cast<int64_t>(out_h) * out_w * out_d;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t tok = idx / out_d, rem = idx - tok * out_d;
    const int c = static_cast<int>(rem % a.d), sub = static_cast<int>(rem / a.d);
    const int dy = sub / a.scale, dx = sub % a.scale;
    const int by = static_cast<int>(tok / out_w), bx = static_cast<int>(tok % out_w);
    const int64_t src_tok = static_cast<int64_t>(by * a.scale + dy) * a.gw + (bx * a.scale + dx);
    a.dst[idx] = a.src[src_tok * a.d + c];
}

static __global__ void __launch_bounds__(256)
    k_gd_router_pool(const float* x, const float* att_logits, float* pooled, int n_tok, int d) {
    const int tid = threadIdx.x;
    __shared__ float sm[8];
    float mx = -INFINITY;
    for (int i = tid; i < n_tok; i += 256) mx = fmaxf(mx, att_logits[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    if ((tid & 31) == 0) sm[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float g = sm[0];
        for (int w = 1; w < 8; ++w) g = fmaxf(g, sm[w]);
        sm[0] = g;
    }
    __syncthreads();
    const float max_v = sm[0];
    __syncthreads();
    float sum = 0.0f;
    for (int i = tid; i < n_tok; i += 256) sum += expf(att_logits[i] - max_v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    if ((tid & 31) == 0) sm[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm[w];
        sm[0] = tot > 0.0f ? 1.0f / tot : 0.0f;
    }
    __syncthreads();
    const float inv = sm[0];
    for (int j = tid; j < d; j += 256) {
        float acc = 0.0f;
        for (int i = 0; i < n_tok; ++i)
            acc = fmaf(expf(att_logits[i] - max_v) * inv, x[static_cast<int64_t>(i) * d + j], acc);
        pooled[j] = acc;
    }
}

}  // namespace tona::cuda::granite_docling
