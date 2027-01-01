// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Device kernels of the GPU tower encoders, one source for HIP and CUDA (included by encoder_hip.hip and
// encoder_cuda.cu after their runtime header). Only the warp shuffle and the half type differ between the runtimes.
#pragma once

#include <cstdint>

#include "media/image/gpu/attn_tile.h"

namespace tona::vision::dev {

#ifdef __CUDACC__
__device__ __forceinline__ float half_at(const void* p, size_t i) {
    return __half2float(static_cast<const __half*>(p)[i]);
}
__device__ __forceinline__ float shfl_xor(float v, int o) { return __shfl_xor_sync(0xffffffffu, v, o); }
#else
__device__ __forceinline__ float half_at(const void* p, size_t i) { return float(static_cast<const _Float16*>(p)[i]); }
__device__ __forceinline__ float shfl_xor(float v, int o) { return __shfl_xor(v, o); }
#endif

// Weight element types of the mmproj file (GGUF type ids)
constexpr int kF32 = 0, kF16 = 1, kQ8_0 = 8, kBF16 = 30;

template <int T>
__device__ __forceinline__ float load_w(const void* p, size_t i) {
    if constexpr (T == kF32) {
        return static_cast<const float*>(p)[i];
    } else if constexpr (T == kF16) {
        return half_at(p, i);
    } else if constexpr (T == kQ8_0) {
        const uint8_t* blk = static_cast<const uint8_t*>(p) + (i >> 5) * 34;
        return half_at(blk, 0) * float(reinterpret_cast<const int8_t*>(blk + 2)[i & 31]);
    } else {
        return __uint_as_float(uint32_t(static_cast<const uint16_t*>(p)[i]) << 16);
    }
}

__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535588f * x * (1.0f + 0.044715f * x * x)));
}

__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f)); }

__device__ __forceinline__ float relu_sqr(float x) { return x > 0.0f ? x * x : 0.0f; }

enum class Epilogue : int { Bias, BiasGelu, BiasGeluErf, BiasAdd, BiasReluSqr };

struct GemmArgs {
    const float* x;  // [m][k]
    const void* w;   // [n][k] in the weight type
    const float* b;  // optional [n] (nullptr for bias-free linear layers)
    float* y;        // [m][y_stride ? y_stride : n]; BiasAdd adds into it
    int m, n, k;
    int y_stride = 0;  // 0 means contiguous stride == n
};

constexpr int kTile = 64, kStep = 16;

// One 64 x 16 tile of each operand into LDS: thread t takes row t / 4 and 4 consecutive k
template <int T>
__device__ __forceinline__ void load_tiles(const GemmArgs& a, int row0, int col0, int k0, float (*sx)[kTile + 1],
                                           float (*sw)[kTile + 1]) {
    const int lr = threadIdx.x / 4, lk = (threadIdx.x % 4) * 4;
    for (int q = 0; q < 4; q++) {
        const int kk = k0 + lk + q, xr = row0 + lr, wr = col0 + lr;
        sx[lk + q][lr] = (xr < a.m && kk < a.k) ? a.x[size_t(xr) * a.k + kk] : 0.0f;
        sw[lk + q][lr] = (wr < a.n && kk < a.k) ? load_w<T>(a.w, size_t(wr) * a.k + kk) : 0.0f;
    }
}

template <Epilogue E>
__device__ __forceinline__ void store_value(const GemmArgs& a, int r, int c, float acc) {
    if (r >= a.m || c >= a.n) return;
    float v = acc + (a.b ? a.b[c] : 0.0f);
    if constexpr (E == Epilogue::BiasGelu) v = gelu_tanh(v);
    if constexpr (E == Epilogue::BiasGeluErf) v = gelu_erf(v);
    if constexpr (E == Epilogue::BiasReluSqr) v = relu_sqr(v);
    const int stride = a.y_stride ? a.y_stride : a.n;
    float* out = &a.y[size_t(r) * stride + c];
    *out = E == Epilogue::BiasAdd ? *out + v : v;
}

// y = x * w^T + b (+ activation, or added to y): 64 x 64 tile, 16 x 16 threads of 4 x 4 outputs, K in steps of 16
template <int T, Epilogue E>
__global__ __launch_bounds__(256) void k_gemm(GemmArgs a) {
    __shared__ float sx[kStep][kTile + 1], sw[kStep][kTile + 1];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    const int row0 = blockIdx.y * kTile, col0 = blockIdx.x * kTile;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < a.k; k0 += kStep) {
        load_tiles<T>(a, row0, col0, k0, sx, sw);
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kStep; kk++)
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += sx[kk][ty * 4 + i] * sw[kk][tx * 4 + j];
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) store_value<E>(a, row0 + ty * 4 + i, col0 + tx * 4 + j, acc[i][j]);
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = warpSize / 2; o > 0; o >>= 1) v += shfl_xor(v, o);
    if (threadIdx.x % warpSize == 0) red[threadIdx.x / warpSize] = v;
    __syncthreads();
    float s = 0;
    for (int i = 0; i < int(blockDim.x) / warpSize; i++) s += red[i];
    __syncthreads();
    return s;
}

__device__ __forceinline__ float block_max(float v, float* red) {
    for (int o = warpSize / 2; o > 0; o >>= 1) v = fmaxf(v, shfl_xor(v, o));
    if (threadIdx.x % warpSize == 0) red[threadIdx.x / warpSize] = v;
    __syncthreads();
    float mx = red[0];
    for (int i = 1; i < int(blockDim.x) / warpSize; i++) mx = fmaxf(mx, red[i]);
    __syncthreads();
    return mx;
}

// One block per row: y = (x - mean) / sqrt(var + eps) * w + b
__global__ void k_layer_norm(const float* x, const float* w, const float* b, float* y, int d, float eps) {
    __shared__ float red[32];
    const float* xr = x + size_t(blockIdx.x) * d;
    float s = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s, red) / float(d);
    float v = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x) v += (xr[i] - mean) * (xr[i] - mean);
    const float inv = 1.0f / sqrtf(block_sum(v, red) / float(d) + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x)
        y[size_t(blockIdx.x) * d + i] = (xr[i] - mean) * inv * w[i] + b[i];
}

struct RopeArgs {
    float* qkv;       // [n][3 E]: Q at 0, K at E
    const int2* pos;  // (.x = row y, .y = column x) of every patch
    int n, heads, D, E;
};

// 2D rotary embedding of Q and K; the angles are products repeated like ggml's, as in the CPU reference
__global__ void k_rope(RopeArgs a) {
    const int r = blockIdx.x, half = a.D / 2, quarter = a.D / 4;
    const float scale = powf(10000.0f, -2.0f / float(half));
    const int i = threadIdx.x % half, which = threadIdx.x / half;  // which: 0 = Q, 1 = K
    if (which > 1) return;
    float t = float(i < quarter ? a.pos[r].x : a.pos[r].y);  // int2 holds (y, x)
    for (int s = 0; s < (i < quarter ? i : i - quarter); s++) t *= scale;
    const float c = cosf(t), sn = sinf(t);
    for (int h = 0; h < a.heads; h++) {
        float* p = a.qkv + size_t(r) * 3 * a.E + size_t(which) * a.E + size_t(h) * a.D;
        const float x0 = p[i], x1 = p[i + half];
        p[i] = x0 * c - x1 * sn;
        p[i + half] = x0 * sn + x1 * c;
    }
}

__device__ __forceinline__ float qk_dot(const float* qv, const float* k, int D) {
    float s = 0.0f;
    for (int d = 0; d < D; d++) s += qv[d] * k[d];
    return s;
}

// One block per (query, head): tiled online-softmax attention over fixed kAttnTile K/V tiles.
// Uses constant static LDS (attn_static_lds_bytes() == 1664 B) and zero dynamic LDS for any sequence length n.
__global__ __launch_bounds__(kAttnBlockThreads) void k_attention(AttnArgs a) {
    __shared__ float red[kAttnMaxWaves];
    __shared__ float qv[kAttnMaxHeadDim];
    __shared__ float sc[kAttnTile];
    const int i = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const size_t qkv_stride = size_t(3) * size_t(a.E);
    const float* q = a.qkv + size_t(i) * qkv_stride + size_t(h) * size_t(a.D);
    if (tid < a.D) qv[tid] = q[tid];
    __syncthreads();

    const float scale = 1.0f / sqrtf(float(a.D));
    const float* k_base = a.qkv + size_t(a.E) + size_t(h) * size_t(a.D);
    const float* v_base = a.qkv + size_t(2) * size_t(a.E) + size_t(h) * size_t(a.D);
    float m_prev = -INFINITY, l_prev = 0.0f, acc = 0.0f;

    for (int t0 = 0; t0 < a.n; t0 += kAttnTile) {
        const int tile_len = (a.n - t0 < kAttnTile) ? (a.n - t0) : kAttnTile;
        float score = -INFINITY;
        if (tid < tile_len) score = qk_dot(qv, k_base + size_t(t0 + tid) * qkv_stride, a.D) * scale;
        const float tile_max = block_max(score, red);
        const float m_new = fmaxf(m_prev, tile_max);
        const float alpha = (l_prev > 0.0f) ? expf(m_prev - m_new) : 0.0f;

        float p = 0.0f;
        if (tid < tile_len) {
            p = (m_new > -INFINITY) ? expf(score - m_new) : 0.0f;
            sc[tid] = p;
        }
        const float tile_sum = block_sum(p, red);

        if (tid < a.D) {
            acc *= alpha;
            for (int j = 0; j < tile_len; j++) acc += sc[j] * v_base[size_t(t0 + j) * qkv_stride + size_t(tid)];
        }
        l_prev = l_prev * alpha + tile_sum;
        m_prev = m_new;
        __syncthreads();
    }

    if (tid < a.D) {
        const float out_v = (l_prev > 0.0f) ? (acc / l_prev) : 0.0f;
        a.out[size_t(i) * size_t(a.E) + size_t(h) * size_t(a.D) + size_t(tid)] = out_v;
    }
}

}  // namespace tona::vision::dev
