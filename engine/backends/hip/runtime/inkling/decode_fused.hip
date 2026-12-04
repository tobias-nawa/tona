// Fused decode/verify kernels for Inkling-2-Mini (T in 1..8): collapse adjacent small-op chains into single launches
// with identical per-element arithmetic (bit-exact against the separate kernels) and optional per-step conv snapshots.
#include <algorithm>
#include <cmath>

#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/reduce_dev.h"

namespace tona::gpu::inkling {

namespace {

constexpr int kThreads = 256;
constexpr int kMaxTaps = 8;
constexpr int kRmsThreads = 768;

__device__ inline void conv_load(const float* hist, int ch, int taps, int c, float (&in)[kMaxTaps]) {
    for (int i = 0; i < taps - 1; i++) in[i] = hist[(int64_t)i * ch + c];
}

__device__ inline float conv_step_reg(float (&in)[kMaxTaps], const float* w, const float* dyn, int taps, int c,
                                      float x) {
    in[taps - 1] = x;
    float acc = 0.0f;
    for (int i = 0; i < taps; i++) acc += in[i] * w[(int64_t)c * taps + i];
    if (dyn)
        for (int lag = 0; lag < taps; lag++) acc += in[taps - 1 - lag] * dyn[lag];
    for (int i = 0; i < taps - 1; i++) in[i] = in[i + 1];
    return (x + acc) / sqrtf((float)((dyn ? 2 : 1) * taps + 1));
}

__device__ inline void conv_store_hist(float* dst, int ch, int taps, int c, const float (&in)[kMaxTaps]) {
    for (int i = 0; i < taps - 1; i++) dst[(int64_t)i * ch + c] = in[i];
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
    const int64_t pos0 = a.pos_dev ? *a.pos_dev : a.pos0;
    float in[kMaxTaps];
    conv_load(a.hist_k, kv, a.taps, c, in);
    for (int t = 0; t < a.tokens; t++) {
        const float* dyn = a.k_dyn ? a.k_dyn + ((int64_t)t * a.nkv + h) * a.taps : nullptr;
        const float v = conv_step_reg(in, a.k_conv, dyn, a.taps, c, a.k_in[(int64_t)t * kv + c]);
        if (a.hist_k_steps) conv_store_hist(a.hist_k_steps + (int64_t)t * a.step_stride, kv, a.taps, c, in);
        const float f = a.qk_clip / fmaxf(sqrtf(block_sum(v * v)), a.qk_clip);
        const int64_t pos = pos0 + t;
        const int64_t cell = a.ring ? pos % a.ring : pos;
        a.K_cache[cell * kv + c] = (_Float16)(v * f);
    }
    conv_store_hist(a.hist_k, kv, a.taps, c, in);
}

__device__ void qkvr_v(const QkvrFused& a, int h, int tid) {
    const int kv = a.nkv * a.hd, c = h * a.hd + tid;
    const int64_t pos0 = a.pos_dev ? *a.pos_dev : a.pos0;
    float in[kMaxTaps];
    conv_load(a.hist_v, kv, a.taps, c, in);
    for (int t = 0; t < a.tokens; t++) {
        const float* dyn = a.v_dyn ? a.v_dyn + ((int64_t)t * a.nkv + h) * a.taps : nullptr;
        const float v = conv_step_reg(in, a.v_conv, dyn, a.taps, c, a.v_in[(int64_t)t * kv + c]);
        if (a.hist_v_steps) conv_store_hist(a.hist_v_steps + (int64_t)t * a.step_stride, kv, a.taps, c, in);
        const float f = 1.0f / sqrtf(block_sum(v * v) / a.hd + a.rms_eps);
        const int64_t pos = pos0 + t;
        const int64_t cell = a.ring ? pos % a.ring : pos;
        a.V_cache[cell * kv + c] = (_Float16)(v * f);
    }
    conv_store_hist(a.hist_v, kv, a.taps, c, in);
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

__global__ void __launch_bounds__(kThreads) k_conv_resid1(ConvResid1 a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.d) return;
    float in[kMaxTaps];
    conv_load(a.hist_o, a.d, a.taps, c, in);
    for (int t = 0; t < a.tokens; t++) {
        const float v = conv_step_reg(in, a.post_conv, nullptr, a.taps, c, a.oproj[(int64_t)t * a.d + c]);
        if (a.hist_steps) conv_store_hist(a.hist_steps + (int64_t)t * a.step_stride, a.d, a.taps, c, in);
        const float cur_v = a.cur[(int64_t)t * a.d + c];
        if (a.push_block) {
            a.blocks[(int64_t)t * a.block_stride + (int64_t)a.nb * a.d + c] = cur_v;
            a.ffn_inp[(int64_t)t * a.d + c] = v;
        } else {
            a.ffn_inp[(int64_t)t * a.d + c] = v + cur_v;
        }
    }
    conv_store_hist(a.hist_o, a.d, a.taps, c, in);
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

__global__ void __launch_bounds__(kThreads) k_combine_conv_resid2(CombineConvResid2 a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.d) return;
    float in[kMaxTaps];
    conv_load(a.hist_f, a.d, a.taps, c, in);
    for (int t = 0; t < a.tokens; t++) {
        float acc = 0.0f;
        for (int i = 0; i < a.n_used; i++)
            acc += a.w[(int64_t)t * a.n_used + i] * a.eout[((int64_t)t * a.n_used + i) * a.d + c];
        const float f = conv_step_reg(in, a.post_conv, nullptr, a.taps, c, acc);
        if (a.hist_steps) conv_store_hist(a.hist_steps + (int64_t)t * a.step_stride, a.d, a.taps, c, in);
        a.cur[(int64_t)t * a.d + c] = f + a.ffn_inp[(int64_t)t * a.d + c];
    }
    conv_store_hist(a.hist_f, a.d, a.taps, c, in);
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

__device__ inline float4 load_bf16x4_df(const uint16_t* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16),
                       __uint_as_float(u.y & 0xffff0000u));
}

template <int NT>
__device__ inline void small_mv_accum(const float* x, int64_t xs, int T, int k, float4 wv, float (&acc)[NT]) {
#pragma unroll
    for (int t = 0; t < NT; t++) {
        if (t >= T) break;
        const float4 xv = reinterpret_cast<const float4*>(x + (int64_t)t * xs)[k];
        acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
}

template <int NT>
__global__ void __launch_bounds__(kThreads) k_small_mv_batch(SmallMvBatch a) {
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    int r = blockIdx.x * (kThreads / kWave) + wave, m = 0;
    while (m < a.n_mats && r >= a.rows[m]) r -= a.rows[m++];
    if (m >= a.n_mats) return;
    const float* x = a.x[m];
    const int64_t xs = a.x_stride[m] ? a.x_stride[m] : a.in;
    const int T = a.tokens, in4 = a.in / 4;
    float acc[NT] = {};
    const bool bf16 = a.type[m] == 30;
    const uint16_t* wb = bf16 ? static_cast<const uint16_t*>(a.w[m]) + (int64_t)r * a.in : nullptr;
    const float4* wf =
        bf16 ? nullptr : reinterpret_cast<const float4*>(static_cast<const float*>(a.w[m]) + (int64_t)r * a.in);
    for (int k = lane; k < in4; k += kWave)
        small_mv_accum<NT>(x, xs, T, k, bf16 ? load_bf16x4_df(wb + 4 * k) : wf[k], acc);
#pragma unroll
    for (int t = 0; t < NT; t++) {
        if (t >= T) break;
        float v = acc[t];
        for (int off = kWave / 2; off > 0; off /= 2) v += __shfl_xor(v, off, kWave);
        if (lane == 0) a.y[m][(int64_t)t * a.rows[m] + r] = v;
    }
}

int blocks(int64_t n) { return (int)((n + kThreads - 1) / kThreads); }

}  // namespace

void small_mv_batch(const SmallMvBatch& a, hipStream_t s) {
    int total = 0;
    for (int m = 0; m < a.n_mats; m++) total += a.rows[m];
    const int per_block = kThreads / kWave;
    const dim3 g((total + per_block - 1) / per_block), b(kThreads);
    if (a.tokens <= 1)
        hipLaunchKernelGGL(k_small_mv_batch<1>, g, b, 0, s, a);
    else if (a.tokens <= 2)
        hipLaunchKernelGGL(k_small_mv_batch<2>, g, b, 0, s, a);
    else if (a.tokens <= 4)
        hipLaunchKernelGGL(k_small_mv_batch<4>, g, b, 0, s, a);
    else
        hipLaunchKernelGGL(k_small_mv_batch<8>, g, b, 0, s, a);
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
