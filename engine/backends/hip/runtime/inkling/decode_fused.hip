// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Fused decode kernels for Inkling-2-Mini (T == 1): collapse adjacent small-op chains into single launches with
// identical per-element arithmetic (bit-exact against the separate kernels).
#include <algorithm>
#include <cmath>

#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/kv8_write.h"
#include "backends/hip/runtime/inkling/reduce_dev.h"

namespace tona::gpu::inkling {

namespace {

constexpr int kThreads = 256;
constexpr int kMaxTaps = 8;
constexpr int kRmsThreads = 768;

struct Conv1Cfg {
    float* hist;
    const float *w, *dyn;
    int ch, taps;
    float* steps;
    int64_t step_stride;
};

struct ConvReg {
    float in[kMaxTaps];
};

__device__ inline void conv_load(const float* hist, int ch, int taps, int c, ConvReg& r) {
    for (int i = 0; i < taps - 1; i++) r.in[i] = hist[(int64_t)i * ch + c];
}

__device__ inline float conv_push(ConvReg& r, const Conv1Cfg& cfg, float x, int c, int t) {
    r.in[cfg.taps - 1] = x;
    float acc = 0.0f;
    for (int i = 0; i < cfg.taps; i++) acc += r.in[i] * cfg.w[(int64_t)c * cfg.taps + i];
    if (cfg.dyn)
        for (int lag = 0; lag < cfg.taps; lag++) acc += r.in[cfg.taps - 1 - lag] * cfg.dyn[lag];
    for (int i = 0; i < cfg.taps - 1; i++) r.in[i] = r.in[i + 1];
    if (cfg.steps) {
        float* const dst = cfg.steps + (int64_t)t * cfg.step_stride;
        for (int i = 0; i < cfg.taps - 1; i++) dst[(int64_t)i * cfg.ch + c] = r.in[i];
    }
    return (x + acc) / sqrtf((float)((cfg.dyn ? 2 : 1) * cfg.taps + 1));
}

__device__ inline void conv_store(float* hist, int ch, int taps, int c, const ConvReg& r) {
    for (int i = 0; i < taps - 1; i++) hist[(int64_t)i * ch + c] = r.in[i];
}

__device__ inline float tau_factor(const QkvrFused& a, int t) {
    if (a.local) return 1.0f;
    const int64_t pos = (a.pos_dev ? *a.pos_dev : a.pos0) + t;
    return 1.0f + a.log_alpha * logf(fmaxf(1.0f, (float)(pos + 1) / a.log_floor));
}

__device__ void qkvr_q(const QkvrFused& a, int h, int tid) {
    for (int t = 0; t < a.tokens; t++) {
        float* q = a.q + ((int64_t)t * a.nh + h) * a.hd;
        float v = q[tid];
        if (a.q_clip) v *= a.q_clip[(int64_t)h * a.hd + tid];
        const float f = a.qk_clip / fmaxf(sqrtf(block_sum(v * v)), a.qk_clip);
        q[tid] = v * f * tau_factor(a, t);
    }
}

__device__ void qkvr_k(const QkvrFused& a, int h, int tid) {
    const int kv = a.nkv * a.hd, c = h * a.hd + tid;
    const int64_t base = a.pos_dev ? *a.pos_dev : a.pos0;
    ConvReg reg;
    conv_load(a.hist_k, kv, a.taps, c, reg);
    for (int t = 0; t < a.tokens; t++) {
        const float* dyn = a.k_dyn ? a.k_dyn + ((int64_t)t * a.nkv + h) * a.taps : nullptr;
        const float v = conv_push(reg, {a.hist_k, a.k_conv, dyn, kv, a.taps, a.hist_k_steps, a.step_stride},
                                  a.k_in[(int64_t)t * kv + c], c, t);
        const float f = a.qk_clip / fmaxf(sqrtf(block_sum(v * v)), a.qk_clip);
        const int64_t pos = base + t;
        if (a.kv8_cache) {
            uint8_t* row = a.kv8_cache + pos * tona::kv8::row_bytes(a.nkv, a.hd, a.kv8_fmt);
            kv8_store_wave(v * f, {row, a.nkv, a.hd, h, false, a.kv8_lv.at(false, pos), a.kv8_lv.rot, a.kv8_fmt}, tid,
                           true);
            continue;
        }
        const int64_t cell = a.ring ? pos % a.ring : pos;
        a.K_cache[cell * kv + c] = (_Float16)(v * f);
    }
    conv_store(a.hist_k, kv, a.taps, c, reg);
}

__device__ void qkvr_v(const QkvrFused& a, int h, int tid) {
    const int kv = a.nkv * a.hd, c = h * a.hd + tid;
    const int64_t base = a.pos_dev ? *a.pos_dev : a.pos0;
    ConvReg reg;
    conv_load(a.hist_v, kv, a.taps, c, reg);
    for (int t = 0; t < a.tokens; t++) {
        const float* dyn = a.v_dyn ? a.v_dyn + ((int64_t)t * a.nkv + h) * a.taps : nullptr;
        const float v = conv_push(reg, {a.hist_v, a.v_conv, dyn, kv, a.taps, a.hist_v_steps, a.step_stride},
                                  a.v_in[(int64_t)t * kv + c], c, t);
        const float f = 1.0f / sqrtf(block_sum(v * v) / a.hd + a.rms_eps);
        const int64_t pos = base + t;
        if (a.kv8_cache) {
            uint8_t* row = a.kv8_cache + pos * tona::kv8::row_bytes(a.nkv, a.hd, a.kv8_fmt);
            kv8_store_wave(v * f, {row, a.nkv, a.hd, h, true, a.kv8_lv.at(true, pos), a.kv8_lv.rot, a.kv8_fmt}, tid,
                           true);
            continue;
        }
        const int64_t cell = a.ring ? pos % a.ring : pos;
        a.V_cache[cell * kv + c] = (_Float16)(v * f);
    }
    conv_store(a.hist_v, kv, a.taps, c, reg);
}

__device__ void qkvr_r(const QkvrFused& a, int h, int tid) {
    for (int t = 0; t < a.tokens; t++) {
        float* r = a.r + ((int64_t)t * a.nh + h) * a.rel;
        float v = tid < a.rel ? r[tid] : 0.0f;
        if (tid < a.rel && a.rel_clip) v *= a.rel_clip[(int64_t)h * a.rel + tid];
        const float f = a.rel_t / fmaxf(sqrtf(block_sum(v * v)), a.rel_t);
        if (tid < a.rel) r[tid] = v * f * tau_factor(a, t);
    }
}

// Grid (max(nh, nkv), 4), block (128): Q clip+tau, K conv+clip+kv, V conv+rms+kv, R clip+tau.
// spill-limit: inkling::k_qkvr_fused vgpr=0 sgpr=3 scratch=36: 36 bytes of scratch per lane; the int8 cache branch
// (kv8_store_wave in qkvr_k and qkvr_v) takes the scalar registers from 100 to 107 and spills 3 of them into vector
// lanes (no scratch added; measured on gfx1200 with ROCm 10.1)
__global__ void __launch_bounds__(128) k_qkvr_fused(QkvrFused a) {
    const int h = blockIdx.x, tid = threadIdx.x;
    if (blockIdx.y == 0) {
        if (h < a.nh) qkvr_q(a, h, tid);
    } else if (blockIdx.y == 1) {
        if (h < a.nkv) qkvr_k(a, h, tid);
    } else if (blockIdx.y == 2) {
        if (h < a.nkv) qkvr_v(a, h, tid);
    } else if (h < a.nh) {
        qkvr_r(a, h, tid);
    }
}

__global__ void __launch_bounds__(kThreads)
    k_mulsig_q8(float* x, const float* g, int n, int8_t* q, tona::gpu::Q8Meta* m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = i < n ? x[i] * sigmoid_f(g[i]) : 0.0f;
    if (i < n) x[i] = v;
    if (q) quantize_q8_warp(v, i, n, q, m);
}

// spill-limit: inkling::k_conv_resid1 vgpr=0 sgpr=0 scratch=36: 36 bytes of scratch per lane, no register
// spilled, cause not analyzed
__global__ void __launch_bounds__(kThreads) k_conv_resid1(ConvResid1 a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.d) return;
    ConvReg reg;
    conv_load(a.hist_o, a.d, a.taps, c, reg);
    for (int t = 0; t < a.tokens; t++) {
        const float v = conv_push(reg, {a.hist_o, a.post_conv, nullptr, a.d, a.taps, a.hist_steps, a.step_stride},
                                  a.oproj[(int64_t)t * a.d + c], c, t);
        const float cur_v = a.cur[(int64_t)t * a.d + c];
        if (a.push_block) {
            a.blocks[(int64_t)t * a.block_stride + (int64_t)a.nb * a.d + c] = cur_v;
            a.ffn_inp[(int64_t)t * a.d + c] = v;
        } else {
            a.ffn_inp[(int64_t)t * a.d + c] = v + cur_v;
        }
    }
    conv_store(a.hist_o, a.d, a.taps, c, reg);
}

__global__ void __launch_bounds__(kThreads) k_situ_q8(Situ a, int8_t* q, tona::gpu::Q8Meta* m) {
    const int64_t total = (int64_t)a.rows * a.ff;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0.0f;
    if (i < total) {
        const int64_t r = i / a.ff, j = i % a.ff;
        const float g = a.gu[r * 2 * a.ff + j], u = a.gu[r * 2 * a.ff + a.ff + j];
        const float act = a.beta * tanhf(g / a.beta) * sigmoid_f(g);
        v = act * (a.lb > 0.0f ? a.lb * tanhf(u / a.lb) : u);
        a.act[i] = v;
    }
    if (q) quantize_q8_warp(v, i, total, q, m);
}

// spill-limit: inkling::k_combine_conv_resid2 vgpr=0 sgpr=0 scratch=36: 36 bytes of scratch per lane, no
// register spilled, cause not analyzed
__global__ void __launch_bounds__(kThreads) k_combine_conv_resid2(CombineConvResid2 a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.d) return;
    ConvReg reg;
    conv_load(a.hist_f, a.d, a.taps, c, reg);
    for (int t = 0; t < a.tokens; t++) {
        float acc = 0.0f;
        const int base_slot = t * a.n_used;
        for (int i = 0; i < a.n_used; i++) acc += a.w[base_slot + i] * a.eout[(int64_t)(base_slot + i) * a.d + c];
        const float f =
            conv_push(reg, {a.hist_f, a.post_conv, nullptr, a.d, a.taps, a.hist_steps, a.step_stride}, acc, c, t);
        a.cur[(int64_t)t * a.d + c] = f + a.ffn_inp[(int64_t)t * a.d + c];
    }
    conv_store(a.hist_f, a.d, a.taps, c, reg);
}

__global__ void __launch_bounds__(kRmsThreads) k_rms_q8_batch(RmsQ8Batch a) {
    const int j = blockIdx.x, t = blockIdx.y, d = a.d;
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave, nw = kRmsThreads / kWave;
    float* x = a.x[j] + (int64_t)t * d;
    const float* w = a.w[j];
    float ss = 0.0f;
    for (int b = wave; b * kWave < d; b += nw) {
        const int i = b * kWave + lane;
        if (i < d) ss += x[i] * x[i];
    }
    const float f = 1.0f / sqrtf(block_sum(ss) / d + a.eps);
    int8_t* q = a.q8_q[j] ? a.q8_q[j] + (int64_t)t * d : nullptr;
    tona::gpu::Q8Meta* m = a.q8_m[j] ? a.q8_m[j] + (int64_t)t * (d / 32) : nullptr;
    for (int b = wave; b * kWave < d; b += nw) {
        const int i = b * kWave + lane;
        const float y = i < d ? x[i] * f * (w ? w[i] : 1.0f) : 0.0f;
        if (i < d) x[i] = y;
        if (q) quantize_q8_warp(y, i, d, q, m);
    }
}

__device__ void small_mv_dot_bf16_v8(const SmallMvBatch& a, int m, int r, int lane, float (&acc)[8]) {
    const uint4* w4 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.w[m]) + (int64_t)r * a.in);
    const int n8 = a.in >> 3;
    for (int k8 = lane; k8 < n8; k8 += kWave) {
        const uint4 raw = w4[k8];
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
        float wv[8];
#pragma unroll
        for (int j = 0; j < 8; j++) wv[j] = __uint_as_float((uint32_t)h[j] << 16);
        const int k0 = k8 * 8;
        for (int t = 0; t < a.tokens; t++) {
            const float4* x4 = reinterpret_cast<const float4*>(a.x[m] + (int64_t)t * a.in + k0);
            const float4 a0 = x4[0], a1 = x4[1];
            acc[t] += a0.x * wv[0] + a0.y * wv[1] + a0.z * wv[2] + a0.w * wv[3] + a1.x * wv[4] + a1.y * wv[5] +
                      a1.z * wv[6] + a1.w * wv[7];
        }
    }
}

__device__ void small_mv_dot_scalar(const SmallMvBatch& a, int m, int r, int lane, float (&acc)[8]) {
    for (int k = lane; k < a.in; k += kWave) {
        const float wv =
            a.type[m] == 30
                ? __uint_as_float((uint32_t)static_cast<const uint16_t*>(a.w[m])[(int64_t)r * a.in + k] << 16)
                : static_cast<const float*>(a.w[m])[(int64_t)r * a.in + k];
        for (int t = 0; t < a.tokens; t++) acc[t] += a.x[m][(int64_t)t * a.in + k] * wv;
    }
}

__global__ void __launch_bounds__(kThreads) k_small_mv_batch(SmallMvBatch a) {
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    int r = blockIdx.x * (kThreads / kWave) + wave;
    int m = 0;
    while (m < a.n_mats && r >= a.rows[m]) r -= a.rows[m++];
    if (m >= a.n_mats) return;
    const int T = a.tokens, rows = a.rows[m];
    float acc[8] = {};
    if (a.type[m] == 30 && (a.in & 7) == 0)
        small_mv_dot_bf16_v8(a, m, r, lane, acc);
    else
        small_mv_dot_scalar(a, m, r, lane, acc);
    for (int t = 0; t < T; t++) {
        float s = acc[t];
        for (int off = kWave / 2; off > 0; off /= 2) s += __shfl_xor(s, off, kWave);
        if (lane == 0) a.y[m][(int64_t)t * rows + r] = s;
    }
}

int blocks(int64_t n) { return (int)((n + kThreads - 1) / kThreads); }

}  // namespace

void small_mv_batch(const SmallMvBatch& a, hipStream_t s) {
    int total = 0;
    for (int m = 0; m < a.n_mats; m++) total += a.rows[m];
    const int per_block = kThreads / kWave;
    hipLaunchKernelGGL(k_small_mv_batch, dim3((total + per_block - 1) / per_block), dim3(kThreads), 0, s, a);
}

void qkvr_fused(const QkvrFused& a, hipStream_t s) {
    hipLaunchKernelGGL(k_qkvr_fused, dim3(std::max(a.nh, a.nkv), 4), dim3(128), 0, s, a);
}

void mulsig_q8(float* x, const float* g, int n, int8_t* q, tona::gpu::Q8Meta* m, hipStream_t s) {
    hipLaunchKernelGGL(k_mulsig_q8, dim3(blocks(n)), dim3(kThreads), 0, s, x, g, n, q, m);
}

void conv_resid1(const ConvResid1& a, hipStream_t s) {
    hipLaunchKernelGGL(k_conv_resid1, dim3(blocks(a.d)), dim3(kThreads), 0, s, a);
}

void situ_q8(const Situ& a, int8_t* q, tona::gpu::Q8Meta* m, hipStream_t s) {
    hipLaunchKernelGGL(k_situ_q8, dim3(blocks((int64_t)a.rows * a.ff)), dim3(kThreads), 0, s, a, q, m);
}

void combine_conv_resid2(const CombineConvResid2& a, hipStream_t s) {
    hipLaunchKernelGGL(k_combine_conv_resid2, dim3(blocks(a.d)), dim3(kThreads), 0, s, a);
}

void rms_q8_batch(const RmsQ8Batch& a, hipStream_t s) {
    hipLaunchKernelGGL(k_rms_q8_batch, dim3(a.n_rows, a.tokens), dim3(kRmsThreads), 0, s, a);
}

}  // namespace tona::gpu::inkling
