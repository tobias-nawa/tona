#include <algorithm>
#include <cmath>

#include "backend/env.h"
#include "gpu/inkling/kernels.h"
#include "gpu/inkling/reduce_dev.h"

namespace tona::gpu::inkling {

namespace {

constexpr int kThreads = 256;
constexpr int kMaxStates = 15;  // blocks + the current state in the depth attention
constexpr int kMaxTaps = 8;
constexpr float kDepthEps = 1e-6f;  // the depth attention's RMS norm (ref::depth_mix)

__device__ void rms_row(const RmsRows& a, int row) {
    const float* x = a.x + (int64_t)row * a.n;
    float* out = a.out + (int64_t)row * a.n;
    float ss = 0;
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) ss += x[i] * x[i];
    const float f = 1.0f / sqrtf(block_sum(ss) / a.n + a.eps);
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) out[i] = x[i] * f * (a.w ? a.w[i] : 1.0f);
}

__global__ void k_rms_rows(RmsRows a) { rms_row(a, blockIdx.x); }

__global__ void k_ctl_norm(CtlNorm a) {
    const float* x = blockIdx.x ? a.b : a.a;
    float* out = a.out + (int64_t)blockIdx.x * a.d;
    float ss = 0;
    for (int i = threadIdx.x; i < a.d; i += blockDim.x) ss += x[i] * x[i];
    const float f = 1.0f / sqrtf(block_sum(ss) / a.d + a.eps);
    for (int i = threadIdx.x; i < a.d; i += blockDim.x) out[i] = x[i] * f;
}

__device__ void clip_row(const ClipRows& a, int row) {
    float* x = a.x + (int64_t)row * a.n;
    const float* scale = a.scale ? a.scale + (int64_t)(row % a.period) * a.n : nullptr;
    float ss = 0;
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) {
        if (scale) x[i] *= scale[i];
        ss += x[i] * x[i];
    }
    const float f = a.t / fmaxf(sqrtf(block_sum(ss)), a.t);
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) x[i] *= f;
}

__global__ void k_clip_rows(ClipRows a) { clip_row(a, blockIdx.x); }

// Block (row, job): the clips of q, k and r and the norm of v of one token in one launch; a block past its job's rows
// leaves at once
__global__ void k_qkvr_rows(QkvrRows a) {
    const ClipRows* c = blockIdx.y == 0 ? &a.q : blockIdx.y == 1 ? &a.k : &a.r;
    if (blockIdx.y == 3) {
        if ((int)blockIdx.x < a.v.rows) rms_row(a.v, blockIdx.x);
    } else if ((int)blockIdx.x < c->rows) {
        clip_row(*c, blockIdx.x);
    }
}

// Block (q, t): query q of token t
__global__ void k_depth_mix(DepthMix a) {
    __shared__ float inv[kMaxStates], prob[kMaxStates];
    const int d = a.d, ns = a.nb + 1, t = blockIdx.y;
    const float* q = a.queries + (int64_t)blockIdx.x * d;
    const float* blocks = a.blocks + t * a.block_stride;
    const float* cur = a.cur + (int64_t)t * d;
    auto state = [&](int s) { return s < a.nb ? blocks + (int64_t)(a.nb - 1 - s) * d : cur; };
    for (int s = 0; s < ns; s++) {
        const float* x = state(s);
        float ss = 0, dot = 0;
        for (int i = threadIdx.x; i < d; i += blockDim.x) ss += x[i] * x[i];
        ss = block_sum(ss);
        const float f = 1.0f / sqrtf(ss / d + kDepthEps);
        for (int i = threadIdx.x; i < d; i += blockDim.x) dot += x[i] * f * q[i];
        dot = block_sum(dot);
        if (threadIdx.x == 0) {
            inv[s] = f;
            prob[s] = dot / sqrtf((float)d);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = prob[0], sum = 0;
        for (int s = 1; s < ns; s++) mx = fmaxf(mx, prob[s]);
        for (int s = 0; s < ns; s++) sum += (prob[s] = expf(prob[s] - mx));
        for (int s = 0; s < ns; s++) prob[s] /= sum;
    }
    __syncthreads();
    float* out = a.out + ((int64_t)t * a.nq + blockIdx.x) * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float acc = 0;
        for (int s = 0; s < ns; s++) acc += prob[s] * (state(s)[i] * inv[s]);
        out[i] = acc;
    }
}

// The same mix with the states handled by waves: wave s norms and scores state s (the block version took one block
// reduction per state and per sum, 18 in a row for 9 states), then one softmax, then every thread sums its elements.
// Block (q, t); 512 threads, at most 15 states.
__global__ void __launch_bounds__(512) k_depth_mix_wave(DepthMix a) {
    __shared__ float inv[kMaxStates], prob[kMaxStates];
    const int d = a.d, ns = a.nb + 1, t = blockIdx.y, wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const float* q = a.queries + (int64_t)blockIdx.x * d;
    const float* blocks = a.blocks + t * a.block_stride;
    const float* cur = a.cur + (int64_t)t * d;
    auto state = [&](int s) { return s < a.nb ? blocks + (int64_t)(a.nb - 1 - s) * d : cur; };
    if (wave < ns) {
        const float* x = state(wave);
        float ss = 0, dot = 0;
        for (int i = lane; i < d; i += 32) ss += x[i] * x[i];
        for (int off = 16; off > 0; off /= 2) ss += __shfl_xor(ss, off, 32);
        const float f = 1.0f / sqrtf(ss / d + kDepthEps);
        for (int i = lane; i < d; i += 32) dot += x[i] * f * q[i];
        for (int off = 16; off > 0; off /= 2) dot += __shfl_xor(dot, off, 32);
        if (lane == 0) inv[wave] = f, prob[wave] = dot / sqrtf((float)d);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = prob[0], sum = 0;
        for (int s = 1; s < ns; s++) mx = fmaxf(mx, prob[s]);
        for (int s = 0; s < ns; s++) sum += (prob[s] = expf(prob[s] - mx));
        for (int s = 0; s < ns; s++) prob[s] /= sum;
    }
    __syncthreads();
    float* out = a.out + ((int64_t)t * a.nq + blockIdx.x) * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float acc = 0;
        for (int s = 0; s < ns; s++) acc += prob[s] * (state(s)[i] * inv[s]);
        out[i] = acc;
    }
}

// One thread per channel walks the tokens in order and keeps the last taps-1 inputs in registers
__device__ void short_conv_channel(const ShortConv& a, int c) {
    float in[kMaxTaps];
    for (int i = 0; i < a.taps - 1; i++) in[i] = a.hist[(int64_t)i * a.ch + c];
    const int heads = a.dyn ? a.ch / a.per_head : 0;
    const float f = 1.0f / sqrtf((float)((a.dyn ? 2 : 1) * a.taps + 1));
    for (int t = 0; t < a.tokens; t++) {
        const float x = a.x[(int64_t)t * a.ch + c];
        in[a.taps - 1] = x;
        float acc = 0;
        for (int i = 0; i < a.taps; i++) acc += in[i] * a.w[(int64_t)c * a.taps + i];
        if (a.dyn) {
            const float* dyn = a.dyn + ((int64_t)t * heads + c / a.per_head) * a.taps;
            for (int lag = 0; lag < a.taps; lag++) acc += in[a.taps - 1 - lag] * dyn[lag];
        }
        a.out[(int64_t)t * a.ch + c] = (x + acc) * f;
        for (int i = 0; i < a.taps - 1; i++) in[i] = in[i + 1];
    }
    for (int i = 0; i < a.taps - 1; i++) a.hist[(int64_t)i * a.ch + c] = in[i];
}

__global__ void k_short_conv(ShortConv a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < a.ch) short_conv_channel(a, c);
}

__global__ void k_short_conv_pair(ShortConvPair p) {
    const ShortConv& a = blockIdx.y ? p.b : p.a;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < a.ch) short_conv_channel(a, c);
}

__global__ void k_controller_mix(ControllerMix a) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)a.tokens * a.d) return;
    const int64_t t = i / a.d, k = i % a.d;
    a.out[i] = (a.cur[i] - tanhf(a.forget[i]) * a.cur[i]) + tanhf(a.gain[i]) * a.msg[t * a.msg_stride + k];
}

__global__ void k_concat_rows(const float* a, const float* b, int64_t b_stride, float* out, int d, int tokens) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)tokens * 2 * d) return;
    const int64_t t = i / (2 * d), k = i % (2 * d);
    out[i] = k < d ? a[t * d + k] : b[t * b_stride + k - d];
}

__global__ void k_mul_sigmoid(float* x, const float* g, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= sigmoid_f(g[i]);
}

__global__ void k_tau_scale_pair(TauPair p) {
    const TauScale& a = blockIdx.y ? p.b : p.a;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)a.per_token * a.tokens) return;
    const int64_t pos = (a.pos_dev ? *a.pos_dev : a.pos0) + i / a.per_token;
    a.x[i] *= 1.0f + a.alpha * logf(fmaxf(1.0f, (float)(pos + 1) / a.floor_pos));
}

__global__ void k_tau_scale(TauScale a) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)a.per_token * a.tokens) return;
    const int64_t pos = (a.pos_dev ? *a.pos_dev : a.pos0) + i / a.per_token;
    a.x[i] *= 1.0f + a.alpha * logf(fmaxf(1.0f, (float)(pos + 1) / a.floor_pos));
}

__global__ void k_to_f16(const float* x, _Float16* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (_Float16)x[i];
}

// Block (t, job): the K and the V row of token t
__global__ void k_kv_write_pair(KvWritePair p) {
    const KvWrite& a = blockIdx.y ? p.v : p.k;
    const int64_t pos = (a.pos_dev ? *a.pos_dev : a.pos0) + blockIdx.x;
    const int64_t cell = a.ring ? pos % a.ring : pos;
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) a.cache[cell * a.n + i] = a.rows[(int64_t)blockIdx.x * a.n + i];
}

__global__ void k_softcap(float* x, int n_real, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = i >= n_real ? -INFINITY : cap * tanhf(x[i] / cap);
}

__global__ void k_copy_rows(StridedCopy a) {
    float* dst = a.dst + (int64_t)blockIdx.x * a.dst_pitch;
    const float* src = a.src + (int64_t)blockIdx.x * a.src_pitch;
    for (int i = threadIdx.x; i < a.width; i += blockDim.x) dst[i] = src[i];
}

int blocks(int64_t n) { return (int)((n + kThreads - 1) / kThreads); }

}  // namespace

void rms_rows(const RmsRows& a, hipStream_t s) {
    hipLaunchKernelGGL(k_rms_rows, dim3(a.rows), dim3(kThreads), 0, s, a);
}
void ctl_norm(const CtlNorm& a, hipStream_t s) { hipLaunchKernelGGL(k_ctl_norm, dim3(2), dim3(kThreads), 0, s, a); }
void clip_rows(const ClipRows& a, hipStream_t s) {
    hipLaunchKernelGGL(k_clip_rows, dim3(a.rows), dim3(kThreads), 0, s, a);
}
void depth_mix(const DepthMix& a, hipStream_t s) {
    static const bool wave_kernel = tona::env::integer("TONA_INKLING_MIX", 0) != 0;
    if (wave_kernel && a.nb + 1 <= kMaxStates)
        hipLaunchKernelGGL(k_depth_mix_wave, dim3(a.nq, a.tokens), dim3(512), 0, s, a);
    else
        hipLaunchKernelGGL(k_depth_mix, dim3(a.nq, a.tokens), dim3(kThreads), 0, s, a);
}
void short_conv(const ShortConv& a, hipStream_t s) {
    hipLaunchKernelGGL(k_short_conv, dim3(blocks(a.ch)), dim3(kThreads), 0, s, a);
}
void controller_mix(const ControllerMix& a, hipStream_t s) {
    hipLaunchKernelGGL(k_controller_mix, dim3(blocks((int64_t)a.tokens * a.d)), dim3(kThreads), 0, s, a);
}
void concat_rows(const ConcatRows& a, hipStream_t s) {
    hipLaunchKernelGGL(k_concat_rows, dim3(blocks((int64_t)a.tokens * 2 * a.d)), dim3(kThreads), 0, s, a.a, a.b,
                       a.b_stride, a.out, a.d, a.tokens);
}
void mul_sigmoid(float* x, const float* g, int n, hipStream_t s) {
    hipLaunchKernelGGL(k_mul_sigmoid, dim3(blocks(n)), dim3(kThreads), 0, s, x, g, n);
}
void tau_scale(const TauScale& a, hipStream_t s) {
    hipLaunchKernelGGL(k_tau_scale, dim3(blocks((int64_t)a.per_token * a.tokens)), dim3(kThreads), 0, s, a);
}
void to_f16(const float* x, _Float16* out, int n, hipStream_t s) {
    hipLaunchKernelGGL(k_to_f16, dim3(blocks(n)), dim3(kThreads), 0, s, x, out, n);
}
void kv_write(const KvWrite& k, const KvWrite& v, hipStream_t s) {
    hipLaunchKernelGGL(k_kv_write_pair, dim3(k.tokens, 2), dim3(kThreads), 0, s, KvWritePair{k, v});
}
void qkvr_rows(const QkvrRows& a, hipStream_t s) {
    const int rows = std::max({a.q.rows, a.k.rows, a.r.rows, a.v.rows});
    hipLaunchKernelGGL(k_qkvr_rows, dim3(rows, 4), dim3(kThreads), 0, s, a);
}
void short_conv(const ShortConv& a, const ShortConv& b, hipStream_t s) {
    hipLaunchKernelGGL(k_short_conv_pair, dim3(blocks(std::max(a.ch, b.ch)), 2), dim3(kThreads), 0, s,
                       ShortConvPair{a, b});
}
void tau_scale(const TauScale& a, const TauScale& b, hipStream_t s) {
    const int64_t n = std::max((int64_t)a.per_token * a.tokens, (int64_t)b.per_token * b.tokens);
    hipLaunchKernelGGL(k_tau_scale_pair, dim3(blocks(n), 2), dim3(kThreads), 0, s, TauPair{a, b});
}
void strided_copy(const StridedCopy& a, hipStream_t s) {
    hipLaunchKernelGGL(k_copy_rows, dim3(a.rows), dim3(kThreads), 0, s, a);
}
void softcap(float* x, int n_real, int n, float cap, hipStream_t s) {
    hipLaunchKernelGGL(k_softcap, dim3(blocks(n)), dim3(kThreads), 0, s, x, n_real, n, cap);
}

}  // namespace tona::gpu::inkling
