// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The element-wise kernels of the Qwen3 embedder. Each one follows the CPU primitive it is checked against (cpu.cpp,
// q8.cpp): sums of squares in double, Q8_0 quantization as ggml, no fused multiply-add (--fmad=false).
#pragma once

#include "backends/cuda/models/qwen3_embed/util.h"

namespace tona::qwen3_embed::cu {

// ggml quantize_row_q8_0 of the 32 values one warp holds (lane i holds element i of the block): int8 value and, from
// lane 0, the F16-rounded scale
__device__ __forceinline__ void quant_block(float v, int8_t* q, float* d) {
    const float amax = warp_max(fabsf(v));
    const float sc = amax / 127.0f, id = sc != 0.0f ? 1.0f / sc : 0.0f;
    *q = (int8_t)roundf(v * id);
    if ((threadIdx.x & 31) == 0) *d = __half2float(__float2half_rn(sc));
}

// h[t] = dequantized embedding row ids[t]; one block per token
__global__ void k_embed(const int8_t* tq, const float* td, const int32_t* ids, float* h, int d) {
    const int t = blockIdx.x, id = ids[t];
    for (int c = threadIdx.x; c < d; c += blockDim.x)
        h[(size_t)t * d + c] = td[(size_t)id * (d / 32) + c / 32] * (float)tq[(size_t)id * d + c];
}

// x = rms_norm(h[t]) * w, quantized to Q8_0 rows (aq [t][d]; the scales block-major, ad [d/32][ld]); one warp per
// token, 8 tokens per block of 256 threads, no block-wide synchronization. The sum of squares is in double, so the
// order of its terms does not change the float result.
struct NormQuantArgs {
    const float *h, *w;
    int8_t* aq;
    float* ad;
    int ld, d;
    float eps;
    int n_tokens;
};

__global__ void __launch_bounds__(256) k_norm_quant(NormQuantArgs a) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= a.n_tokens) return;
    const float* x = a.h + (size_t)t * a.d;
    double ss = 0;
    for (int c = lane; c < a.d; c += 32) ss += (double)x[c] * x[c];
    ss = warp_sum(ss);
    const float scale = 1.0f / sqrtf((float)(ss / a.d) + a.eps);
    for (int g = 0; g < a.d / 32; g++) {
        const int c = g * 32 + lane;
        quant_block(x[c] * scale * a.w[c], &a.aq[(size_t)t * a.d + c], &a.ad[(size_t)g * a.ld + t]);
    }
}

// Per head RMS norm and NeoX RoPE of x [t][n_heads][hd], rounded to FP16 into out; one warp per (token, head). pos[t]
// is the position of the token in its sequence; hd is a multiple of 64 and at most 256.
struct QkNormRopeArgs {
    const float* x;
    __half* out;
    const float *w, *cs, *sn;
    const int32_t* pos;
    int n_tokens, n_heads, hd;
    float eps;
};

__global__ void k_qk_norm_rope(QkNormRopeArgs a) {
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (gw >= a.n_tokens * a.n_heads) return;
    const int t = gw / a.n_heads;
    const float* v = a.x + (size_t)gw * a.hd;
    __half* o = a.out + (size_t)gw * a.hd;
    const int per = a.hd / 32, half = a.hd / 2;
    float e[8];
    double ss = 0;
    for (int j = 0; j < per; j++) e[j] = v[lane + 32 * j], ss += (double)e[j] * e[j];
    ss = warp_sum(ss);
    const float scale = 1.0f / sqrtf((float)(ss / a.hd) + a.eps);
    for (int j = 0; j < per; j++) e[j] = e[j] * scale * a.w[lane + 32 * j];
    const float* c = a.cs + (size_t)a.pos[t] * half;
    const float* s = a.sn + (size_t)a.pos[t] * half;
    for (int j = 0; j < per / 2; j++) {
        const int i = lane + 32 * j;
        const float x0 = e[j], x1 = e[j + per / 2];
        o[i] = __float2half_rn(x0 * c[i] - x1 * s[i]);
        o[i + half] = __float2half_rn(x0 * s[i] + x1 * c[i]);
    }
}

// The vector of each sequence: RMS norm of the hidden state of its last token with w, then L2 normalization;
// one block of 256 threads per sequence. last[s] is the row of that token in h.
__global__ void k_final(const float* h, const int32_t* last, const float* w, float* out, int d, float eps) {
    __shared__ float y[4096];
    __shared__ double red[8], red2[8];
    const int s = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* x = h + (size_t)last[s] * d;
    double ss = 0;
    for (int c = threadIdx.x; c < d; c += blockDim.x) ss += (double)x[c] * x[c];
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    double tot = 0;
    for (int i = 0; i < 8; i++) tot += red[i];
    const float scale = 1.0f / sqrtf((float)(tot / d) + eps);
    double n2 = 0;
    for (int c = threadIdx.x; c < d; c += blockDim.x) y[c] = x[c] * scale * w[c], n2 += (double)y[c] * y[c];
    n2 = warp_sum(n2);
    if (lane == 0) red2[warp] = n2;
    __syncthreads();
    double all = 0;
    for (int i = 0; i < 8; i++) all += red2[i];
    const float inv = all > 0 ? (float)(1.0 / sqrt(all)) : 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) out[(size_t)s * d + c] = y[c] * inv;
}

}  // namespace tona::qwen3_embed::cu
