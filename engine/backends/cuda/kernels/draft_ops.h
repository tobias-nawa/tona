// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// DFlash drafter backbone kernels for Bolt on CUDA: gated conv1d (kernel 2), QK-norm + RoPE + sliding-window KV ring,
// non-causal attention over ring and block with per-head sinks. Math follows cpu/dflash.cpp. Dynamic inputs (the
// position) come from device memory, so CUDA Graphs are captured once per width.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace tona::cuda::kern {

struct DrStep {
    int32_t pos;  // position after the last committed token (first position of the block)
    int32_t pad;
};

__device__ __forceinline__ float dr_block_max(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    const int w = threadIdx.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[w] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) t = fmaxf(t, red[i]);
    return t;
}

static __global__ void k_dr_set_step(DrStep* step, int32_t pos) { step->pos = pos, step->pad = 0; }

__device__ __forceinline__ float dr_block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    const int w = threadIdx.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[w] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) t += red[i];
    return t;
}

struct DrNormArgs {
    const float *x, *w;
    float* y;
    float* ring;  // optional: row (pos - m + b) % ring_rows also gets the output
    const DrStep* step;
    int n, m, ring_rows;
    float eps, in_scale;
};

// y = rmsnorm(x * in_scale) * w per row (the per-tensor NVFP4 scale of the producing matrix goes in in_scale)
static __global__ void k_dr_norm(DrNormArgs a) {
    __shared__ float red[32];
    const int b = blockIdx.x;
    const float* xb = a.x + (int64_t)b * a.n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) {
        const float v = xb[i] * a.in_scale;
        ss += v * v;
    }
    const float inv = rsqrtf(dr_block_sum(ss, red) / (float)a.n + a.eps);
    float* rdst = nullptr;
    if (a.ring) rdst = a.ring + (int64_t)(((a.step->pos - a.m + b) % a.ring_rows + a.ring_rows) % a.ring_rows) * a.n;
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) {
        const float o = xb[i] * a.in_scale * inv * a.w[i];
        a.y[(int64_t)b * a.n + i] = o;
        if (rdst) rdst[i] = o;
    }
}

struct DrConvArgs {
    const float *in, *dyn, *base;
    float* out;
    int d, group, nb, side;
    bool accum;
    float in_scale;
};

// out[t][c] (+)= sum over tap<=t of (dyn[t][g + G (tap + 2 side)] + base[c + d (tap + 2 side)]) * in[t - tap][c] * s
static __global__ void k_dr_conv(DrConvArgs a) {
    const int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (int64_t)a.nb * a.d) return;
    const int b = (int)(t / a.d), ch = (int)(t % a.d), G = a.d / a.group, P = 4 * G, g = ch / a.group;
    float acc = 0.0f;
    for (int tap = 0; tap < 2 && tap <= b; tap++) {
        const float x = a.in[(int64_t)(b - tap) * a.d + ch] * a.in_scale;
        acc += (a.dyn[(int64_t)b * P + g + G * (tap + 2 * a.side)] + a.base[ch + a.d * (tap + 2 * a.side)]) * x;
    }
    a.out[t] = a.accum ? a.out[t] + acc : acc;
}

struct DrQkArgs {
    float* q;  // [nb][nh][128] in place; nullptr when injecting context
    const float *q_norm, *k, *v, *k_norm;
    __half *Kc, *Vc;
    const DrStep* step;
    int nb, nh, nkv, ring, commit;  // commit > 0: context rows at pos - commit + b, else block rows at pos + b
    float eps, rope_base, q_scale, k_scale, v_scale;
};

__device__ __forceinline__ void dr_rope_pair(float& x0, float& x1, int i, int64_t pos, float base) {
    const double theta = (double)pos * pow((double)base, -2.0 * i / 128.0);
    const double c = cos(theta), s = sin(theta);
    const float a = x0, b = x1;
    x0 = (float)((double)a * c - (double)b * s);
    x1 = (float)((double)a * s + (double)b * c);
}

// One warp, one 128-wide head: RMSNorm with weight, NeoX RoPE; lane holds elements lane + 32 k
__device__ __forceinline__ void dr_norm_rope(const float* src, float scale, const float* w, int64_t pos, float base,
                                             float eps, float (&v)[4]) {
    const int lane = threadIdx.x & 31;
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        v[k] = src[lane + 32 * k] * scale;
        ss += v[k] * v[k];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
    const float inv = rsqrtf(ss / 128.0f + eps);
#pragma unroll
    for (int k = 0; k < 4; k++) v[k] *= inv * w[lane + 32 * k];
    dr_rope_pair(v[0], v[2], lane, pos, base);
    dr_rope_pair(v[1], v[3], lane + 32, pos, base);
}

// q heads (block only) and K, V of nkv heads into the KV ring (one warp per unit)
static __global__ void k_dr_qk(DrQkArgs a) {
    const int lane = threadIdx.x & 31;
    const int64_t unit = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int nh = a.q ? a.nh : 0, per = nh + a.nkv;
    if (unit >= (int64_t)a.nb * per) return;
    const int b = (int)(unit / per), u = (int)(unit % per);
    const int64_t pos = a.commit > 0 ? a.step->pos - a.commit + b : a.step->pos + b;
    float v[4];
    if (u < nh) {
        float* qh = a.q + ((int64_t)b * a.nh + u) * 128;
        dr_norm_rope(qh, a.q_scale, a.q_norm, pos, a.rope_base, a.eps, v);
        for (int k = 0; k < 4; k++) qh[lane + 32 * k] = v[k];
        return;
    }
    const int h = u - nh;
    const int64_t slot = pos % a.ring;
    dr_norm_rope(a.k + ((int64_t)b * a.nkv + h) * 128, a.k_scale, a.k_norm, pos, a.rope_base, a.eps, v);
    for (int k = 0; k < 4; k++) {
        a.Kc[(slot * a.nkv + h) * 128 + lane + 32 * k] = __float2half(v[k]);
        a.Vc[(slot * a.nkv + h) * 128 + lane + 32 * k] =
            __float2half(a.v[((int64_t)b * a.nkv + h) * 128 + lane + 32 * k] * a.v_scale);
    }
}

struct DrAttnArgs {
    const float* q;
    const __half *Kc, *Vc;
    const float* sinks;  // [nh] or nullptr
    float* out;          // [nb][nh * 128]
    const DrStep* step;
    int nb, nh, nkv, swa, ring;
    float scale;
};

__device__ __forceinline__ float dot_h16(const float (&q)[16], uint4 r0, uint4 r1) {
    const uint32_t w[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const float2 k = __half22float2(*reinterpret_cast<const __half2*>(&w[i]));
        dot = fmaf(q[2 * i], k.x, dot);
        dot = fmaf(q[2 * i + 1], k.y, dot);
    }
    return dot;
}

// Scaled scores of query (b, h) against cells c0 .. c0 + n - 1 into sc
__device__ __forceinline__ void dr_attn_scores(const DrAttnArgs& a, int h, int b, int64_t c0, int n, float* sc) {
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5, kvh = h / (a.nh / a.nkv);
    const int sl = lane & 7, cw = lane >> 3;
    float q[16];
    const float4* qp = reinterpret_cast<const float4*>(a.q + ((int64_t)b * a.nh + h) * 128 + sl * 16);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float4 v = qp[i];
        q[4 * i] = v.x, q[4 * i + 1] = v.y, q[4 * i + 2] = v.z, q[4 * i + 3] = v.w;
    }
    for (int base = wv * 4; base < n; base += 32) {
        const int ci = base + cw;
        float dot = 0.0f;
        if (ci < n) {
            const uint4* kp =
                reinterpret_cast<const uint4*>(a.Kc + (((c0 + ci) % a.ring) * a.nkv + kvh) * 128 + sl * 16);
            dot = dot_h16(q, kp[0], kp[1]);
        }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
        if (sl == 0 && ci < n) sc[ci] = dot * a.scale;
    }
}

// Window attention of every (block row, head): cells [max(0, p - swa + 1), pos + nb), sink folded in as a zero value.
// Scores: 8 lanes per cell (32 bytes of K each), 32 cells per round; values: one warp per cell row (8 bytes of V per
// lane), 8 cell groups summed at the end. A warp per cell with 2-byte V loads per thread was latency bound at 260 us
// per layer (research/measurements/2026-11-29-cuda-drafter-kernels-3090ti.md).
static __global__ void __launch_bounds__(256) k_dr_attn(DrAttnArgs a) {
    extern __shared__ float sc[];
    __shared__ float red[32];
    __shared__ float4 part[8][32];
    const int h = blockIdx.x, b = blockIdx.y, lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    const int64_t pos = a.step->pos, p = pos + b;
    const int64_t c0 = a.swa > 0 ? (p - a.swa + 1 > 0 ? p - a.swa + 1 : 0) : 0;
    const int n = (int)(pos + a.nb - c0), kvh = h / (a.nh / a.nkv);
    dr_attn_scores(a, h, b, c0, n, sc);
    __syncthreads();
    float mx = -INFINITY;
    for (int ci = threadIdx.x; ci < n; ci += 256) mx = fmaxf(mx, sc[ci]);
    mx = fmaxf(dr_block_max(mx, red), a.sinks ? a.sinks[h] : -INFINITY);
    float sum = 0.0f;
    for (int ci = threadIdx.x; ci < n; ci += 256) {
        const float e = __expf(sc[ci] - mx);
        sc[ci] = e;
        sum += e;
    }
    sum = dr_block_sum(sum, red);
    if (a.sinks) sum += __expf(a.sinks[h] - mx);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int ci = wv; ci < n; ci += 8) {
        const uint2 raw = reinterpret_cast<const uint2*>(a.Vc + (((c0 + ci) % a.ring) * a.nkv + kvh) * 128)[lane];
        const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        const float e = sc[ci];
        acc.x = fmaf(e, v0.x, acc.x), acc.y = fmaf(e, v0.y, acc.y);
        acc.z = fmaf(e, v1.x, acc.z), acc.w = fmaf(e, v1.y, acc.w);
    }
    part[wv][lane] = acc;
    __syncthreads();
    if (threadIdx.x >= 128) return;
    const int d = threadIdx.x;
    float o = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; g++) o += reinterpret_cast<const float*>(&part[g][d >> 2])[d & 3];
    a.out[((int64_t)b * a.nh + h) * 128 + d] = o / sum;
}

struct DrSwigluArgs {
    const float *g, *u;
    float* out;
    int n;
    float g_scale, u_scale;
};

static __global__ void k_dr_swiglu(DrSwigluArgs a) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    const float g = a.g[i] * a.g_scale;
    a.out[i] = (g / (1.0f + expf(-g))) * (a.u[i] * a.u_scale);
}

// Row (pos - 1) % rows of the anchor ring, the encoder context vector g_{pos-1} of LiLiCorr
static __global__ void k_dr_anchor(const float* ring, const DrStep* step, int rows, int d, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d) out[i] = ring[(int64_t)(((step->pos - 1) % rows + rows) % rows) * d + i];
}

// Feature tap: rows t >= first of R [nt][d] go to feat[row0 + t - first][tap * d ...] (row stride ntaps * d)
struct FeatTapArgs {
    const float* R;
    float* feat;
    int nt, d, tap, ntaps, first;
    int64_t row0;
};

static __global__ void k_feat_tap(FeatTapArgs a) {
    const int t = a.first + blockIdx.y;
    if (t >= a.nt) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.d)
        a.feat[(a.row0 + blockIdx.y) * (int64_t)a.ntaps * a.d + (int64_t)a.tap * a.d + i] = a.R[(int64_t)t * a.d + i];
}

}  // namespace tona::cuda::kern
