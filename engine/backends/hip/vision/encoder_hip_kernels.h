// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Device kernels of the HIP tower encoder (included by encoder_hip.hip only).
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace tona::vision::dev {

// Weight element types of the mmproj file (GGUF type ids)
constexpr int kF32 = 0, kF16 = 1, kBF16 = 30;

template <int T>
__device__ __forceinline__ float load_w(const void* p, size_t i) {
    if constexpr (T == kF32) {
        return static_cast<const float*>(p)[i];
    } else if constexpr (T == kF16) {
        return float(static_cast<const _Float16*>(p)[i]);
    } else {
        return __uint_as_float(uint32_t(static_cast<const uint16_t*>(p)[i]) << 16);
    }
}

__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535588f * x * (1.0f + 0.044715f * x * x)));
}

enum class Epilogue : int { Bias, BiasGelu, BiasAdd };

struct GemmArgs {
    const float* x;  // [m][k]
    const void* w;   // [n][k] in the weight type
    const float* b;  // [n]
    float* y;        // [m][n]; BiasAdd adds into it
    int m, n, k;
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
    float v = acc + a.b[c];
    if constexpr (E == Epilogue::BiasGelu) v = gelu_tanh(v);
    float* out = &a.y[size_t(r) * a.n + c];
    *out = E == Epilogue::BiasAdd ? *out + v : v;
}

// y = x * w^T + b (+ GELU, or added to y): 64 x 64 tile, 16 x 16 threads of 4 x 4 outputs, K in steps of 16 through LDS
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
    for (int o = warpSize / 2; o > 0; o >>= 1) v += __shfl_xor(v, o);
    if (threadIdx.x % warpSize == 0) red[threadIdx.x / warpSize] = v;
    __syncthreads();
    float s = 0;
    for (int i = 0; i < int(blockDim.x) / warpSize; i++) s += red[i];
    __syncthreads();
    return s;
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

struct AttnArgs {
    const float* qkv;  // [n][3 E], Q and K already rotated
    float* out;        // [n][E]
    int n, heads, D, E;
};

// One block per (query, head): scores in dynamic LDS (n floats), softmax, weighted sum of V
__global__ __launch_bounds__(256) void k_attention(AttnArgs a) {
    extern __shared__ float sc[];
    __shared__ float red[32], qv[128];
    const int i = blockIdx.x, h = blockIdx.y;
    const float* q = a.qkv + size_t(i) * 3 * a.E + size_t(h) * a.D;
    for (int d = threadIdx.x; d < a.D; d += blockDim.x) qv[d] = q[d];
    __syncthreads();
    const float scale = 1.0f / sqrtf(float(a.D));
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < a.n; j += blockDim.x) {
        const float* k = a.qkv + size_t(j) * 3 * a.E + a.E + size_t(h) * a.D;
        float s = 0;
        for (int d = 0; d < a.D; d++) s += qv[d] * k[d];
        sc[j] = s * scale;
        mx = fmaxf(mx, sc[j]);
    }
    for (int o = warpSize / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o));
    if (threadIdx.x % warpSize == 0) red[threadIdx.x / warpSize] = mx;
    __syncthreads();
    mx = red[0];
    for (int w = 1; w < int(blockDim.x) / warpSize; w++) mx = fmaxf(mx, red[w]);
    __syncthreads();
    float sum = 0;
    for (int j = threadIdx.x; j < a.n; j += blockDim.x) sum += (sc[j] = expf(sc[j] - mx));
    sum = block_sum(sum, red);
    for (int d = threadIdx.x; d < a.D; d += blockDim.x) {
        const float* v = a.qkv + 2 * size_t(a.E) + size_t(h) * a.D + d;
        float o = 0;
        for (int j = 0; j < a.n; j++) o += sc[j] / sum * v[size_t(j) * 3 * a.E];
        a.out[size_t(i) * a.E + size_t(h) * a.D + d] = o;
    }
}

}  // namespace tona::vision::dev
