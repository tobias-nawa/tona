// Fused decode kernels for Inkling-2-Mini (T == 1): collapse adjacent small-op chains into single launches with
// identical per-element arithmetic (bit-exact against the separate kernels).
#include <algorithm>
#include <cmath>

#include "backends/hip/runtime/inkling/kernels.h"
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
};

__device__ inline float conv_step1(const Conv1Cfg& cfg, float x, int c) {
    float in[kMaxTaps];
    for (int i = 0; i < cfg.taps - 1; i++) in[i] = cfg.hist[(int64_t)i * cfg.ch + c];
    in[cfg.taps - 1] = x;
    float acc = 0.0f;
    for (int i = 0; i < cfg.taps; i++) acc += in[i] * cfg.w[(int64_t)c * cfg.taps + i];
    if (cfg.dyn)
        for (int lag = 0; lag < cfg.taps; lag++) acc += in[cfg.taps - 1 - lag] * cfg.dyn[lag];
    for (int i = 0; i < cfg.taps - 1; i++) cfg.hist[(int64_t)i * cfg.ch + c] = in[i + 1];
    return (x + acc) / sqrtf((float)((cfg.dyn ? 2 : 1) * cfg.taps + 1));
}

__device__ inline float tau_factor(const QkvrFused& a) {
    if (a.local) return 1.0f;
    const int64_t pos = a.pos_dev ? *a.pos_dev : a.pos0;
    return 1.0f + a.log_alpha * logf(fmaxf(1.0f, (float)(pos + 1) / a.log_floor));
}

__device__ void qkvr_q(const QkvrFused& a, int h, int tid) {
    float* q = a.q + (int64_t)h * a.hd;
    float v = q[tid];
    if (a.q_clip) v *= a.q_clip[(int64_t)h * a.hd + tid];
    const float f = a.qk_clip / fmaxf(sqrtf(block_sum(v * v)), a.qk_clip);
    q[tid] = v * f * tau_factor(a);
}

__device__ void qkvr_k(const QkvrFused& a, int h, int tid) {
    const int kv = a.nkv * a.hd, c = h * a.hd + tid;
    const float* dyn = a.k_dyn ? a.k_dyn + (int64_t)h * a.taps : nullptr;
    const float v = conv_step1({a.hist_k, a.k_conv, dyn, kv, a.taps}, a.k_in[c], c);
    const float f = a.qk_clip / fmaxf(sqrtf(block_sum(v * v)), a.qk_clip);
    const int64_t pos = a.pos_dev ? *a.pos_dev : a.pos0;
    const int64_t cell = a.ring ? pos % a.ring : pos;
    a.K_cache[cell * kv + c] = (_Float16)(v * f);
}

__device__ void qkvr_v(const QkvrFused& a, int h, int tid) {
    const int kv = a.nkv * a.hd, c = h * a.hd + tid;
    const float* dyn = a.v_dyn ? a.v_dyn + (int64_t)h * a.taps : nullptr;
    const float v = conv_step1({a.hist_v, a.v_conv, dyn, kv, a.taps}, a.v_in[c], c);
    const float f = 1.0f / sqrtf(block_sum(v * v) / a.hd + a.rms_eps);
    const int64_t pos = a.pos_dev ? *a.pos_dev : a.pos0;
    const int64_t cell = a.ring ? pos % a.ring : pos;
    a.V_cache[cell * kv + c] = (_Float16)(v * f);
}

__device__ void qkvr_r(const QkvrFused& a, int h, int tid) {
    float* r = a.r + (int64_t)h * a.rel;
    float v = tid < a.rel ? r[tid] : 0.0f;
    if (tid < a.rel && a.rel_clip) v *= a.rel_clip[(int64_t)h * a.rel + tid];
    const float f = a.rel_t / fmaxf(sqrtf(block_sum(v * v)), a.rel_t);
    if (tid < a.rel) r[tid] = v * f * tau_factor(a);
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
    const float v = conv_step1({a.hist_o, a.post_conv, nullptr, a.d, a.taps}, a.oproj[c], c);
    if (a.push_block) {
        a.blocks[(int64_t)a.nb * a.d + c] = a.cur[c];
        a.ffn_inp[c] = v;
    } else {
        a.ffn_inp[c] = v + a.cur[c];
    }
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
    float acc = 0.0f;
    for (int i = 0; i < a.n_used; i++) acc += a.w[i] * a.eout[(int64_t)i * a.d + c];
    const float f = conv_step1({a.hist_f, a.post_conv, nullptr, a.d, a.taps}, acc, c);
    a.cur[c] = f + a.ffn_inp[c];
}

__global__ void __launch_bounds__(kRmsThreads) k_rms_q8_batch(RmsQ8Batch a) {
    const int j = blockIdx.x, d = a.d;
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave, nw = kRmsThreads / kWave;
    float* x = a.x[j];
    const float* w = a.w[j];
    float ss = 0.0f;
    for (int b = wave; b * kWave < d; b += nw) {
        const int i = b * kWave + lane;
        if (i < d) ss += x[i] * x[i];
    }
    const float f = 1.0f / sqrtf(block_sum(ss) / d + a.eps);
    int8_t* q = a.q8_q[j];
    tona::gpu::Q8Meta* m = a.q8_m[j];
    for (int b = wave; b * kWave < d; b += nw) {
        const int i = b * kWave + lane;
        const float y = i < d ? x[i] * f * (w ? w[i] : 1.0f) : 0.0f;
        if (i < d) x[i] = y;
        if (q) quantize_q8_warp(y, i, d, q, m);
    }
}

__global__ void __launch_bounds__(kThreads) k_small_mv_batch(SmallMvBatch a) {
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    int r = blockIdx.x * (kThreads / kWave) + wave;
    int m = 0;
    while (m < a.n_mats && r >= a.rows[m]) r -= a.rows[m++];
    if (m >= a.n_mats) return;
    const float* x = a.x[m];
    float acc = 0.0f;
    if (a.type[m] == 30) {
        const uint16_t* w = static_cast<const uint16_t*>(a.w[m]) + (int64_t)r * a.in;
        for (int k = lane; k < a.in; k += kWave) acc += x[k] * __uint_as_float((uint32_t)w[k] << 16);
    } else {
        const float* w = static_cast<const float*>(a.w[m]) + (int64_t)r * a.in;
        for (int k = lane; k < a.in; k += kWave) acc += x[k] * w[k];
    }
    for (int off = kWave / 2; off > 0; off /= 2) acc += __shfl_xor(acc, off, kWave);
    if (lane == 0) a.y[m][r] = acc;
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
    hipLaunchKernelGGL(k_rms_q8_batch, dim3(a.n_rows), dim3(kRmsThreads), 0, s, a);
}

}  // namespace tona::gpu::inkling
