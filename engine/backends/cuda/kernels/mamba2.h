// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Mamba-2 SSM kernels: causal conv1d+bias+SiLU, coalesced decode scan, register-resident prefill scan,
// and fused SiLU-gated group RMSNorm. Architecture-agnostic pure math (no ArchId or model headers).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/ops.h"

namespace tona::cuda::kern {

struct MambaConvArgs {
    const float* zxbcdt;  // [nb, in_proj_dim], xbc starts at offset inner
    const float* cw;      // [conv_dim, k_size]
    const float* cb;      // [conv_dim]
    float* state;         // [k_size - 1, conv_dim]
    float* out;           // [nb, conv_dim]
    int inner;
    int conv_dim;
    int in_proj_dim;
    int k_size;
    int nb;
    float in_scale;
};

// Causal depthwise conv1d + bias + SiLU over nb tokens (bit-identical across decode nb=1..8 and prefill).
static __global__ void k_mamba_conv_silu(MambaConvArgs a) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= a.conv_dim) return;
    const int km1 = a.k_size - 1;
    float hist[8];
    for (int i = 0; i < km1; ++i) hist[i] = a.state[static_cast<int64_t>(i) * a.conv_dim + ch];
    const float* wc = a.cw + static_cast<int64_t>(ch) * a.k_size;
    const float bias = a.cb[ch];
    for (int b = 0; b < a.nb; ++b) {
        const float cur = a.zxbcdt[static_cast<int64_t>(b) * a.in_proj_dim + a.inner + ch] * a.in_scale;
        float acc = 0.0f;
        for (int k = 0; k < km1; ++k) acc += wc[k] * hist[k];
        acc += wc[km1] * cur;
        a.out[static_cast<int64_t>(b) * a.conv_dim + ch] = op_silu(acc + bias);
        for (int i = 0; i + 1 < km1; ++i) hist[i] = hist[i + 1];
        if (km1 > 0) hist[km1 - 1] = cur;
    }
    for (int i = 0; i < km1; ++i) a.state[static_cast<int64_t>(i) * a.conv_dim + ch] = hist[i];
}

// Parallel causal conv1d + bias + SiLU over (ch, t) for prefill (5x faster than sequential k_mamba_conv_silu,
// bit-identical FP32 accumulation order). Must be followed by k_mamba_conv_save_state.
static __global__ void k_mamba_conv_silu_batch(MambaConvArgs a) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (ch >= a.conv_dim || t >= a.nb) return;
    const int km1 = a.k_size - 1;
    const float* wc = a.cw + static_cast<int64_t>(ch) * a.k_size;
    const float bias = a.cb[ch];
    float acc = 0.0f;
    for (int k = 0; k < km1; ++k) {
        const int src_t = t - (km1 - k);
        const float v = (src_t < 0)
                            ? a.state[static_cast<int64_t>(src_t + km1) * a.conv_dim + ch]
                            : (a.zxbcdt[static_cast<int64_t>(src_t) * a.in_proj_dim + a.inner + ch] * a.in_scale);
        acc += wc[k] * v;
    }
    const float cur = a.zxbcdt[static_cast<int64_t>(t) * a.in_proj_dim + a.inner + ch] * a.in_scale;
    acc += wc[km1] * cur;
    a.out[static_cast<int64_t>(t) * a.conv_dim + ch] = op_silu(acc + bias);
}

static __global__ void k_mamba_conv_save_state(MambaConvArgs a) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= a.conv_dim) return;
    const int km1 = a.k_size - 1;
    float next_h[8];
    for (int i = 0; i < km1; ++i) {
        const int src_t = a.nb - km1 + i;
        next_h[i] = (src_t < 0) ? a.state[static_cast<int64_t>(src_t + km1) * a.conv_dim + ch]
                                : (a.zxbcdt[static_cast<int64_t>(src_t) * a.in_proj_dim + a.inner + ch] * a.in_scale);
    }
    for (int i = 0; i < km1; ++i) a.state[static_cast<int64_t>(i) * a.conv_dim + ch] = next_h[i];
}

struct MambaScanArgs {
    const float* conv;     // [nb, conv_dim]: [x (inner) | B (G*N) | C (G*N)]
    const float* dt_in;    // [nb, dt_stride] + dt_off = raw_dt[b, h]
    const float* dt_bias;  // [heads]
    const float* a_vec;    // [heads]
    const float* d_skip;   // [heads]
    float* state;          // [inner, state_size]
    float* y_out;          // [nb, inner] (optional: nullptr during rollback)
    int inner;
    int heads;
    int head_dim;
    int state_size;
    int groups;
    int conv_dim;
    int dt_stride;
    int dt_off;
    int nb;
    float in_scale;
};

__device__ __forceinline__ float mamba_softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

template <int N, int Bit>
__device__ __forceinline__ void mb_halve(const float (&p)[2 * N], float (&q)[N], int lane) {
    const bool hi = (lane & Bit) != 0;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float keep = hi ? p[j + N] : p[j];
        const float send = hi ? p[j] : p[j + N];
        q[j] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, Bit);
    }
}

// Warp-only FP32 reduction for 8 state rows (N = 128 = 32 lanes x 4): returns dot product of row (lane >> 2) in lane.
// Zero FP64 and zero __syncthreads() (matching engine/gpu/mamba_dev.h mb_read).
__device__ __forceinline__ float mb_read_8x4(const float (&sv)[8][4], const float (&cv)[4], int lane) {
    float p[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float a = sv[r][0] * cv[0];
        a = fmaf(sv[r][1], cv[1], a);
        a = fmaf(sv[r][2], cv[2], a);
        p[r] = fmaf(sv[r][3], cv[3], a);
    }
    float q4[4];
    float q2[2];
    float q1[1];
    mb_halve<4, 16>(p, q4, lane);
    mb_halve<2, 8>(q4, q2, lane);
    mb_halve<1, 4>(q2, q1, lane);
    float t = q1[0];
    t += __shfl_xor_sync(0xFFFFFFFFu, t, 2);
    t += __shfl_xor_sync(0xFFFFFFFFu, t, 1);
    return t;
}

// Unified warp-only Mamba-2 scan for state_size == 128 and head_dim % 8 == 0 (decode, rollback, and prefill).
// Each warp owns 8 head_dim rows x 128 state columns in registers (sv[8][4]) across all nb tokens, giving bit-exact
// identity across decode widths B=1..8, replay_recurrent, and chunked prefill with zero FP64 and zero __syncthreads().
static __global__ void __launch_bounds__(128) k_mamba_scan_warp_128(MambaScanArgs a) {
    const int slices = a.head_dim >> 3;
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (gw >= a.heads * slices) return;
    const int lane = threadIdx.x & 31;
    const int h = gw / slices;
    const int i0 = (gw % slices) << 3;
    const int g = h / (a.heads / a.groups);
    const float a_val = a.a_vec[h];
    const float d_val = a.d_skip[h];
    const float dtb = a.dt_bias[h];
    const int row_base = h * a.head_dim + i0;
    const int b_off = a.inner + g * 128 + lane;
    const int c_off = a.inner + (a.groups + g) * 128 + lane;

    float sv[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float* srow = a.state + static_cast<int64_t>(row_base + r) * 128;
#pragma unroll
        for (int k = 0; k < 4; ++k) sv[r][k] = srow[lane + 32 * k];
    }

    const int out_r = lane >> 2;
    for (int t = 0; t < a.nb; ++t) {
        const float raw_dt = a.dt_in[static_cast<int64_t>(t) * a.dt_stride + a.dt_off + h] * a.in_scale + dtb;
        const float dt = mamba_softplus(raw_dt);
        const float dec = expf(dt * a_val);
        const float* cb = a.conv + static_cast<int64_t>(t) * a.conv_dim;
        float bv[4];
        float cv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            bv[k] = cb[b_off + 32 * k];
            cv[k] = cb[c_off + 32 * k];
        }
        float xv[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            xv[r] = cb[row_base + r];
            const float xdt = xv[r] * dt;
#pragma unroll
            for (int k = 0; k < 4; ++k) sv[r][k] = fmaf(bv[k], xdt, sv[r][k] * dec);
        }
        if (a.y_out) {
            const float ysum = mb_read_8x4(sv, cv, lane);
            if ((lane & 3) == 0)
                a.y_out[static_cast<int64_t>(t) * a.inner + row_base + out_r] = ysum + xv[out_r] * d_val;
        }
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float* srow = a.state + static_cast<int64_t>(row_base + r) * 128;
#pragma unroll
        for (int k = 0; k < 4; ++k) srow[lane + 32 * k] = sv[r][k];
    }
}

// General fallback Mamba-2 scan for arbitrary state_size (e.g. mini-models with state_size < 128). Grid: (heads),
// blk=32.
static __global__ void k_mamba_scan_gen(MambaScanArgs a) {
    const int h = blockIdx.x;
    const int lane = threadIdx.x;
    if (h >= a.heads) return;
    const int g = h / (a.heads / a.groups);
    const float a_val = a.a_vec[h];
    const float d_val = a.d_skip[h];
    const float dtb = a.dt_bias[h];
    for (int t = 0; t < a.nb; ++t) {
        const float raw_dt = a.dt_in[static_cast<int64_t>(t) * a.dt_stride + a.dt_off + h] * a.in_scale + dtb;
        const float dt = mamba_softplus(raw_dt);
        const float dec = expf(dt * a_val);
        const float* cb = a.conv + static_cast<int64_t>(t) * a.conv_dim;
        const float* B = cb + a.inner + g * a.state_size;
        const float* C = cb + a.inner + (a.groups + g) * a.state_size;
        for (int i = 0; i < a.head_dim; ++i) {
            const int at = h * a.head_dim + i;
            const float xv = cb[at];
            const float x_dt = xv * dt;
            float* srow = a.state + static_cast<int64_t>(at) * a.state_size;
            double acc = 0.0;
            for (int n = lane; n < a.state_size; n += 32) {
                const float sv = srow[n] * dec + B[n] * x_dt;
                srow[n] = sv;
                acc += static_cast<double>(sv) * static_cast<double>(C[n]);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0 && a.y_out)
                a.y_out[static_cast<int64_t>(t) * a.inner + at] = static_cast<float>(acc) + xv * d_val;
        }
    }
}

inline void launch_mamba_scan(const MambaScanArgs& a, bool, cudaStream_t st) {
    if (a.state_size == 128 && (a.head_dim & 7) == 0) {
        const int total_warps = a.heads * (a.head_dim >> 3);
        k_mamba_scan_warp_128<<<(total_warps + 3) / 4, 128, 0, st>>>(a);
    } else {
        k_mamba_scan_gen<<<a.heads, 32, 0, st>>>(a);
    }
}

struct MambaGateNormArgs {
    float* y;             // [nb, inner] in-place
    const float* zxbcdt;  // [nb, in_proj_dim], z is [0..inner)
    const float* norm_w;  // [inner]
    __half* y_f16;        // optional [nb, inner] F16 output for prefill
    int inner;
    int groups;
    int in_proj_dim;
    float eps;
    float in_scale;
    int8_t* xq = nullptr;     // optional [nb, inner] Q8 output for decode
    Q8Meta* xmeta = nullptr;  // optional [nb, inner / 32] Q8 meta for decode
};

__device__ __forceinline__ void mamba_gnorm_write_q8(const MambaGateNormArgs& a, float* yg, const float* wg, int off,
                                                     int b, float inv) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int subs = (a.inner / a.groups) >> 5;
    const int sub_base = b * (a.inner >> 5) + (off >> 5);
    for (int sub = warp; sub < subs; sub += 8) {
        const int i = sub * 32 + lane;
        const float v = yg[i] * inv * wg[i];
        yg[i] = v;
        float amax = fabsf(v);
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, sh));
        const float d = __fdiv_rn(amax, 127.0f);
        const int32_t q = (d > 0.0f) ? max(-127, min(127, __float2int_rn(__fdiv_rn(v, d)))) : 0;
        const int sg = sub_base + sub;
        a.xq[sg * 32 + lane] = static_cast<int8_t>(q);
        int32_t hsum = q;
#pragma unroll
        for (int sh = 8; sh > 0; sh >>= 1) hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, sh);
        const int32_t s0 = __shfl_sync(0xFFFFFFFFu, hsum, 0);
        const int32_t s1 = __shfl_sync(0xFFFFFFFFu, hsum, 16);
        if (lane == 0) a.xmeta[sg] = {d, static_cast<int16_t>(s0), static_cast<int16_t>(s1)};
    }
}

// Fused y *= silu(z * in_scale) + per-group RMSNorm (+ optional F16 or Q8 output). Grid: (groups, nb), block = 256.
static __global__ void k_mamba_gate_gnorm(MambaGateNormArgs a) {
    const int g = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int gsz = a.inner / a.groups;
    const int off = g * gsz;
    float* yg = a.y + static_cast<int64_t>(b) * a.inner + off;
    const float* zg = a.zxbcdt + static_cast<int64_t>(b) * a.in_proj_dim + off;
    const float* wg = a.norm_w + off;
    float ss = 0.0f;
    for (int i = tid; i < gsz; i += blockDim.x) {
        const float v = yg[i] * op_silu(zg[i] * a.in_scale);
        yg[i] = v;
        ss += v * v;
    }
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, sh);
    __shared__ float ws[8];
    if ((tid & 31) == 0) ws[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += ws[k];
        ws[0] = rsqrtf(tot / static_cast<float>(gsz) + a.eps);
    }
    __syncthreads();
    const float inv = ws[0];
    if (a.xq && a.xmeta && (gsz & 31) == 0) {
        mamba_gnorm_write_q8(a, yg, wg, off, b, inv);
        return;
    }
    __half* y16 = a.y_f16 ? (a.y_f16 + static_cast<int64_t>(b) * a.inner + off) : nullptr;
    for (int i = tid; i < gsz; i += blockDim.x) {
        const float v = yg[i] * inv * wg[i];
        yg[i] = v;
        if (y16) y16[i] = __float2half_rn(v);
    }
}

static __global__ void k_add_scaled(float* __restrict__ dst, const float* __restrict__ src, float scale, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i] * scale;
}

}  // namespace tona::cuda::kern
