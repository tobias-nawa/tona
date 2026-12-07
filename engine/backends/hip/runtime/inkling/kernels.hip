// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/reduce_dev.h"
#include "base/env.h"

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
    if ((a.n & 3) == 0) {
        const int n4 = a.n >> 2;
        float4* const x4 = reinterpret_cast<float4*>(x);
        const float4* const s4 = scale ? reinterpret_cast<const float4*>(scale) : nullptr;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            if (s4) {
                const float4 sv = s4[i];
                v = {v.x * sv.x, v.y * sv.y, v.z * sv.z, v.w * sv.w};
                x4[i] = v;
            }
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float f = a.t / fmaxf(sqrtf(block_sum(ss)), a.t);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            x4[i] = {v.x * f, v.y * f, v.z * f, v.w * f};
        }
        return;
    }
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

// The same mix in one pass over the states: every thread adds up the square sum and the dot with the query of ALL
// states (ns <= 15) for its channels, one batched block reduction gives all 2 ns sums, then the softmax and the
// weighted sum. The block version above takes two block reductions per state (18 in a row for 9 states, 1.5 ms of a
// decode pass). The dot is taken on the raw state and scaled by the norm factor afterwards, so the rounding differs
// from the version above (rule 3). With a.norm set, the RMS norm with the weight of this query follows in the same
// block, in the order of k_rms_rows (bit-identical to the separate launch). Block (q, t); d <= kMaxPer * 256.
constexpr int kMixThreads = 768;  // d = 2304 is three channels per thread; 24 waves
constexpr int kMaxPer = 4;

struct MixShared {
    float part[kMixThreads / kWave][2 * kMaxStates], tot[2 * kMaxStates], inv[kMaxStates], prob[kMaxStates];
};

struct MixStates {
    const float *blocks, *cur;
    int nb, d;
    __device__ const float* operator()(int s) const { return s < nb ? blocks + (int64_t)(nb - 1 - s) * d : cur; }
};

// The batched block reduction of the square sums and dots of every state into sh.tot
__device__ void mix_reduce(MixShared& sh, const float (&ss)[kMaxStates], const float (&dot)[kMaxStates], int ns) {
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
#pragma unroll
    for (int s = 0; s < kMaxStates; s++)
        if (s < ns) {
            float a1 = ss[s], a2 = dot[s];
            for (int off = kWave / 2; off > 0; off /= 2)
                a1 += __shfl_xor(a1, off, kWave), a2 += __shfl_xor(a2, off, kWave);
            if (lane == 0) sh.part[wave][s] = a1, sh.part[wave][kMaxStates + s] = a2;
        }
    __syncthreads();
    if (threadIdx.x < 2 * kMaxStates && (int)(threadIdx.x % kMaxStates) < ns) {
        float v = 0;
        for (int w = 0; w < kMixThreads / kWave; w++) v += sh.part[w][threadIdx.x];
        sh.tot[threadIdx.x] = v;
    }
    __syncthreads();
}

__device__ void mix_softmax(MixShared& sh, int ns, int d) {
    float mx = -INFINITY, sum = 0;
    for (int s = 0; s < ns; s++) {
        sh.inv[s] = 1.0f / sqrtf(sh.tot[s] / d + kDepthEps);
        sh.prob[s] = sh.tot[kMaxStates + s] * sh.inv[s] / sqrtf((float)d);
        mx = fmaxf(mx, sh.prob[s]);
    }
    for (int s = 0; s < ns; s++) sum += (sh.prob[s] = expf(sh.prob[s] - mx));
    for (int s = 0; s < ns; s++) sh.prob[s] /= sum;
}

__device__ void mix_write_out(const DepthMix& a, const float (&v)[kMaxPer], float ss2, int t) {
    const int d = a.d, wave = threadIdx.x / kWave, lane = threadIdx.x % kWave, nw = kMixThreads / kWave;
    const float* w = a.norm[blockIdx.x];
    const float f = w ? 1.0f / sqrtf(block_sum(ss2) / d + a.norm_eps) : 1.0f;
    float* out = a.out + ((int64_t)t * a.nq + blockIdx.x) * d;
    int8_t* q8_q = a.q8_q[blockIdx.x] ? a.q8_q[blockIdx.x] + (int64_t)t * d : nullptr;
    tona::gpu::Q8Meta* q8_m = a.q8_m[blockIdx.x] ? a.q8_m[blockIdx.x] + (int64_t)t * (d / 32) : nullptr;
    for (int b = wave, k = 0; b * kWave < d; b += nw, k++) {
        const int i = b * kWave + lane;
        const float y = i < d ? (w ? v[k] * f * w[i] : v[k]) : 0.0f;
        if (i < d) out[i] = y;
        if (q8_q) quantize_q8_warp(y, i, d, q8_q, q8_m);
    }
}

}  // namespace
}  // namespace tona::gpu::inkling

#include "backends/hip/runtime/inkling/depth_mix_multi.h"
#include "backends/hip/runtime/inkling/row_wave.h"

namespace tona::gpu::inkling {
namespace {

__global__ void __launch_bounds__(kMixThreads) k_depth_mix_batched(DepthMix a) {
    __shared__ MixShared sh;
    const int d = a.d, ns = a.nb + 1, t = blockIdx.y;
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave, nw = kMixThreads / kWave;
    const float* q = a.queries + (int64_t)blockIdx.x * d;
    const MixStates state{a.blocks + t * a.block_stride, a.cur + (int64_t)t * d, a.nb, d};
    float ss[kMaxStates] = {}, dot[kMaxStates] = {};
    for (int b = wave; b * kWave < d; b += nw) {
        const int i = b * kWave + lane;
        if (i >= d) continue;
        const float qi = q[i];
#pragma unroll
        for (int s = 0; s < kMaxStates; s++)
            if (s < ns) {
                const float x = state(s)[i];
                ss[s] += x * x, dot[s] += x * qi;
            }
    }
    mix_reduce(sh, ss, dot, ns);
    if (threadIdx.x == 0) mix_softmax(sh, ns, d);
    __syncthreads();
    float v[kMaxPer], ss2 = 0;
    for (int b = wave, k = 0; b * kWave < d; b += nw, k++) {
        const int i = b * kWave + lane;
        float acc = 0;
        if (i < d)
            for (int s = 0; s < ns; s++) acc += sh.prob[s] * (state(s)[i] * sh.inv[s]);
        v[k] = acc, ss2 += acc * acc;
    }
    mix_write_out(a, v, ss2, t);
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

__global__ void k_ctl_norm_rows(CtlNormRows a) {
    const int t = blockIdx.y, half = blockIdx.x;
    const float* x = half ? a.b + (int64_t)t * a.b_stride : a.a + (int64_t)t * a.d;
    float* out = a.out + ((int64_t)t * 2 + half) * a.d;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < a.d; i += blockDim.x) ss += x[i] * x[i];
    const float f = 1.0f / sqrtf(block_sum(ss) / a.d + a.eps);
    for (int i = threadIdx.x; i < a.d; i += blockDim.x) out[i] = x[i] * f;
}

__global__ void k_short_conv_2d(ShortConv a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= a.ch || t >= a.tokens) return;
    const int heads = a.dyn ? a.ch / a.per_head : 0;
    const float f = 1.0f / sqrtf((float)((a.dyn ? 2 : 1) * a.taps + 1));
    float in[kMaxTaps];
    for (int i = 0; i < a.taps; i++) {
        const int st = t - (a.taps - 1) + i;
        in[i] = st < 0 ? a.hist[(int64_t)(st + a.taps - 1) * a.ch + c] : a.x[(int64_t)st * a.ch + c];
    }
    const float x = in[a.taps - 1];
    float acc = 0.0f;
    for (int i = 0; i < a.taps; i++) acc += in[i] * a.w[(int64_t)c * a.taps + i];
    if (a.dyn) {
        const float* dyn = a.dyn + ((int64_t)t * heads + c / a.per_head) * a.taps;
        for (int lag = 0; lag < a.taps; lag++) acc += in[a.taps - 1 - lag] * dyn[lag];
    }
    a.out[(int64_t)t * a.ch + c] = (x + acc) * f;
}

__global__ void k_short_conv_hist(ShortConv a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.ch) return;
    const int h = a.taps - 1;
    if (a.hist_steps) {
        for (int t = 0; t < a.tokens; t++) {
            float* dst = a.hist_steps + (int64_t)t * a.step_stride;
            for (int i = 0; i < h; i++) {
                const int st = t + 1 - h + i;
                dst[(int64_t)i * a.ch + c] =
                    st < 0 ? a.hist[(int64_t)(st + h) * a.ch + c] : a.x[(int64_t)st * a.ch + c];
            }
        }
    }
    float nh[kMaxTaps];
    for (int i = 0; i < h; i++) {
        const int st = a.tokens - h + i;
        nh[i] = st < 0 ? a.hist[(int64_t)(st + h) * a.ch + c] : a.x[(int64_t)st * a.ch + c];
    }
    for (int i = 0; i < h; i++) a.hist[(int64_t)i * a.ch + c] = nh[i];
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

__global__ void k_controller_mix_v4(ControllerMix a) {
    const int k4 = (int)(blockIdx.x * blockDim.x + threadIdx.x), t = (int)blockIdx.y;
    const int d4 = a.d >> 2;
    if (k4 >= d4 || t >= a.tokens) return;
    const int64_t off = (int64_t)t * d4 + k4;
    const float4 c = reinterpret_cast<const float4*>(a.cur)[off];
    const float4 fg = reinterpret_cast<const float4*>(a.forget)[off];
    const float4 gn = reinterpret_cast<const float4*>(a.gain)[off];
    const float4 m = reinterpret_cast<const float4*>(a.msg + (int64_t)t * a.msg_stride)[k4];
    reinterpret_cast<float4*>(a.out)[off] = {
        (c.x - tanhf(fg.x) * c.x) + tanhf(gn.x) * m.x, (c.y - tanhf(fg.y) * c.y) + tanhf(gn.y) * m.y,
        (c.z - tanhf(fg.z) * c.z) + tanhf(gn.z) * m.z, (c.w - tanhf(fg.w) * c.w) + tanhf(gn.w) * m.w};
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

struct Half4 {
    _Float16 x, y, z, w;
};

__global__ void k_to_f16_v4(const float4* x, Half4* out, int n4) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n4) return;
    const float4 v = x[i];
    out[i] = {(_Float16)v.x, (_Float16)v.y, (_Float16)v.z, (_Float16)v.w};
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
    for (int i = threadIdx.x; i < a.n; i += blockDim.x)
        a.cache[cell * a.n + i] = (_Float16)a.rows[(int64_t)blockIdx.x * a.n + i];
}

__global__ void k_softcap(float* x, int n_real, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float* const row = x + (int64_t)blockIdx.y * n;
    row[i] = i >= n_real ? -INFINITY : cap * tanhf(row[i] / cap);
}

__global__ void k_copy_rows(StridedCopy a) {
    float* dst = a.dst + (int64_t)blockIdx.x * a.dst_pitch;
    const float* src = a.src + (int64_t)blockIdx.x * a.src_pitch;
    for (int i = threadIdx.x; i < a.width; i += blockDim.x) dst[i] = src[i];
}

int blocks(int64_t n) { return (int)((n + kThreads - 1) / kThreads); }

}  // namespace

void rms_rows(const RmsRows& a, hipStream_t s) {
    if (a.n <= 128 && (a.n & 3) == 0) {
        hipLaunchKernelGGL(k_rms_rows_wave, dim3((a.rows + kWaveRowsPerBlk - 1) / kWaveRowsPerBlk), dim3(kThreads), 0,
                           s, a);
        return;
    }
    hipLaunchKernelGGL(k_rms_rows, dim3(a.rows), dim3(kThreads), 0, s, a);
}
void ctl_norm(const CtlNorm& a, hipStream_t s) { hipLaunchKernelGGL(k_ctl_norm, dim3(2), dim3(kThreads), 0, s, a); }
void ctl_norm_rows(const CtlNormRows& a, hipStream_t s) {
    hipLaunchKernelGGL(k_ctl_norm_rows, dim3(2, a.tokens), dim3(kThreads), 0, s, a);
}
void clip_rows(const ClipRows& a, hipStream_t s) {
    if (a.n <= 128 && (a.n & 3) == 0) {
        hipLaunchKernelGGL(k_clip_rows_wave, dim3((a.rows + kWaveRowsPerBlk - 1) / kWaveRowsPerBlk), dim3(kThreads), 0,
                           s, a);
        return;
    }
    hipLaunchKernelGGL(k_clip_rows, dim3(a.rows), dim3(kThreads), 0, s, a);
}
void depth_mix(const DepthMix& a, hipStream_t s) {
    static const int mode = (int)tona::env::integer("TONA_INKLING_MIX", 2);
    if (mode >= 2 && a.nb + 1 <= kMaxStates && a.d <= kMaxPer * kMixThreads && a.d % kWave == 0)
        depth_mix_batched(a, s);
    else
        hipLaunchKernelGGL(k_depth_mix, dim3(a.nq, a.tokens), dim3(kThreads), 0, s, a);
}
void depth_mix_batched(const DepthMix& a, hipStream_t s) {
    if (a.nb + 1 > kMaxStates || a.d > kMaxPer * kMixThreads)
        throw std::runtime_error("inkling::depth_mix: too many states");
    if (a.tokens > 1 && a.nq > 1 && a.nq <= 4 && (a.d & 3) == 0 && !a.q8_q[0]) {
        hipLaunchKernelGGL(k_depth_mix_multi, dim3((unsigned)a.tokens), dim3(kThreads), 0, s, a);
        return;
    }
    hipLaunchKernelGGL(k_depth_mix_batched, dim3(a.nq, a.tokens), dim3(kMixThreads), 0, s, a);
}
void short_conv(const ShortConv& a, hipStream_t s) {
    if (a.tokens > 1) {
        hipLaunchKernelGGL(k_short_conv_2d, dim3(blocks(a.ch), a.tokens), dim3(kThreads), 0, s, a);
        hipLaunchKernelGGL(k_short_conv_hist, dim3(blocks(a.ch)), dim3(kThreads), 0, s, a);
        return;
    }
    hipLaunchKernelGGL(k_short_conv, dim3(blocks(a.ch)), dim3(kThreads), 0, s, a);
}
void controller_mix(const ControllerMix& a, hipStream_t s) {
    if ((a.d & 3) == 0 && (a.msg_stride & 3) == 0) {
        hipLaunchKernelGGL(k_controller_mix_v4, dim3((unsigned)blocks(a.d >> 2), (unsigned)a.tokens), dim3(kThreads), 0,
                           s, a);
        return;
    }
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
    if ((n & 3) == 0) {
        hipLaunchKernelGGL(k_to_f16_v4, dim3((unsigned)blocks(n >> 2)), dim3(kThreads), 0, s,
                           reinterpret_cast<const float4*>(x), reinterpret_cast<Half4*>(out), n >> 2);
        return;
    }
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
void softcap(float* x, int n_real, int n, float cap, hipStream_t s, int rows) {
    hipLaunchKernelGGL(k_softcap, dim3(blocks(n), rows), dim3(kThreads), 0, s, x, n_real, n, cap);
}

}  // namespace tona::gpu::inkling
