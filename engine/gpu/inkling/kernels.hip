#include <cmath>

#include "gpu/inkling/kernels.h"
#include "gpu/inkling/reduce_dev.h"

namespace tona::gpu::inkling {

namespace {

constexpr int kThreads = 256;
constexpr int kMaxStates = 15;  // blocks + the current state in the depth attention
constexpr int kMaxTaps = 8;
constexpr float kDepthEps = 1e-6f;  // the depth attention's RMS norm (ref::depth_mix)

__global__ void k_rms_rows(RmsRows a) {
    const float* x = a.x + (int64_t)blockIdx.x * a.n;
    float* out = a.out + (int64_t)blockIdx.x * a.n;
    float ss = 0;
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) ss += x[i] * x[i];
    const float f = 1.0f / sqrtf(block_sum(ss) / a.n + a.eps);
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) out[i] = x[i] * f * (a.w ? a.w[i] : 1.0f);
}

__global__ void k_clip_rows(ClipRows a) {
    float* x = a.x + (int64_t)blockIdx.x * a.n;
    const float* scale = a.scale ? a.scale + (int64_t)blockIdx.x * a.n : nullptr;
    float ss = 0;
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) {
        if (scale) x[i] *= scale[i];
        ss += x[i] * x[i];
    }
    const float f = a.t / fmaxf(sqrtf(block_sum(ss)), a.t);
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) x[i] *= f;
}

__global__ void k_depth_mix(DepthMix a) {
    __shared__ float inv[kMaxStates], prob[kMaxStates];
    const int d = a.d, ns = a.nb + 1;
    const float* q = a.queries + (int64_t)blockIdx.x * d;
    auto state = [&](int s) { return s < a.nb ? a.blocks + (int64_t)(a.nb - 1 - s) * d : a.cur; };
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
    float* out = a.out + (int64_t)blockIdx.x * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float acc = 0;
        for (int s = 0; s < ns; s++) acc += prob[s] * (state(s)[i] * inv[s]);
        out[i] = acc;
    }
}

__global__ void k_short_conv(ShortConv a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.ch) return;
    float in[kMaxTaps];
    for (int i = 0; i < a.taps - 1; i++) in[i] = a.hist[(int64_t)i * a.ch + c];
    in[a.taps - 1] = a.x[c];
    float acc = 0;
    for (int i = 0; i < a.taps; i++) acc += in[i] * a.w[(int64_t)c * a.taps + i];
    if (a.dyn)
        for (int lag = 0; lag < a.taps; lag++) acc += in[a.taps - 1 - lag] * a.dyn[(c / a.per_head) * a.taps + lag];
    const float f = 1.0f / sqrtf((float)((a.dyn ? 2 : 1) * a.taps + 1));
    a.out[c] = (a.x[c] + acc) * f;
    for (int i = 0; i < a.taps - 1; i++) a.hist[(int64_t)i * a.ch + c] = in[i + 1];
}

__global__ void k_controller_mix(const float* cur, const float* msg, const float* gain, const float* forget, float* out,
                                 int d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d) out[i] = (cur[i] - tanhf(forget[i]) * cur[i]) + tanhf(gain[i]) * msg[i];
}

__global__ void k_mul_sigmoid(float* x, const float* g, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= sigmoid_f(g[i]);
}

__global__ void k_scale(float* x, float f, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= f;
}

__global__ void k_situ(const float* gu, float* act, int ff, float beta, float lb) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= ff) return;
    const float g = gu[j], u = gu[ff + j];
    const float a = beta * tanhf(g / beta) * sigmoid_f(g);
    act[j] = a * (lb > 0.0f ? lb * tanhf(u / lb) : u);
}

__global__ void k_to_f16(const float* x, _Float16* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (_Float16)x[i];
}

__global__ void k_softcap(float* x, int n_real, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = i >= n_real ? -INFINITY : cap * tanhf(x[i] / cap);
}

// Larger of two (key, index) candidates; ties go to the lower index
__device__ inline bool better(float v, int i, float ov, int oi) { return v > ov || (v == ov && i < oi); }

__global__ void k_route(Route a) {
    __shared__ float key[256], score[256], red_v[8];
    __shared__ int red_i[8], sel[32];
    const int t = threadIdx.x, nw = blockDim.x / kWave;
    float s = 0, k = -INFINITY;
    if (t < a.n_expert) k = (s = sigmoid_f(a.logits[t])) + (a.bias ? a.bias[t] : 0.0f);
    key[t] = k;
    score[t] = s;
    __syncthreads();
    for (int r = 0; r < a.n_used; r++) {
        float v = key[t];
        int vi = t;
        for (int off = kWave / 2; off > 0; off /= 2) {
            const float pv = __shfl_xor(v, off, kWave);
            const int pi = __shfl_xor(vi, off, kWave);
            if (better(pv, pi, v, vi)) v = pv, vi = pi;
        }
        if (t % kWave == 0) red_v[t / kWave] = v, red_i[t / kWave] = vi;
        __syncthreads();
        if (t == 0) {
            float bv = red_v[0];
            int bi = red_i[0];
            for (int w = 1; w < nw; w++)
                if (better(red_v[w], red_i[w], bv, bi)) bv = red_v[w], bi = red_i[w];
            sel[r] = bi;
        }
        __syncthreads();
        if (t == sel[r]) key[t] = -INFINITY;
        __syncthreads();
    }
    if (t == 0) {
        float sum = 0;
        for (int r = 0; r < a.n_used; r++) sum += score[sel[r]];
        for (int r = 0; r < a.n_used; r++) {
            a.idx[r] = sel[r];
            a.w[r] = score[sel[r]] / (sum + a.eps) * a.scale;
        }
    }
}

int blocks(int n) { return (n + kThreads - 1) / kThreads; }

}  // namespace

void rms_rows(const RmsRows& a, hipStream_t s) {
    hipLaunchKernelGGL(k_rms_rows, dim3(a.rows), dim3(kThreads), 0, s, a);
}
void clip_rows(const ClipRows& a, hipStream_t s) {
    hipLaunchKernelGGL(k_clip_rows, dim3(a.rows), dim3(kThreads), 0, s, a);
}
void depth_mix(const DepthMix& a, hipStream_t s) {
    hipLaunchKernelGGL(k_depth_mix, dim3(a.nq), dim3(kThreads), 0, s, a);
}
void short_conv(const ShortConv& a, hipStream_t s) {
    hipLaunchKernelGGL(k_short_conv, dim3(blocks(a.ch)), dim3(kThreads), 0, s, a);
}
void controller_mix(const ControllerMix& a, hipStream_t s) {
    hipLaunchKernelGGL(k_controller_mix, dim3(blocks(a.d)), dim3(kThreads), 0, s, a);
}
void mul_sigmoid(float* x, const float* g, int n, hipStream_t s) {
    hipLaunchKernelGGL(k_mul_sigmoid, dim3(blocks(n)), dim3(kThreads), 0, s, x, g, n);
}
void scale(float* x, float f, int n, hipStream_t s) {
    hipLaunchKernelGGL(k_scale, dim3(blocks(n)), dim3(kThreads), 0, s, x, f, n);
}
void situ(const float* gu, float* act, int ff, float beta, float lb, hipStream_t s) {
    hipLaunchKernelGGL(k_situ, dim3(blocks(ff)), dim3(kThreads), 0, s, gu, act, ff, beta, lb);
}
void to_f16(const float* x, _Float16* out, int n, hipStream_t s) {
    hipLaunchKernelGGL(k_to_f16, dim3(blocks(n)), dim3(kThreads), 0, s, x, out, n);
}
void route(const Route& a, hipStream_t s) {
    const int threads = (a.n_expert + kWave - 1) / kWave * kWave;
    hipLaunchKernelGGL(k_route, dim3(1), dim3(threads), 0, s, a);
}
void softcap(float* x, int n_real, int n, float cap, hipStream_t s) {
    hipLaunchKernelGGL(k_softcap, dim3(blocks(n)), dim3(kThreads), 0, s, x, n_real, n, cap);
}

}  // namespace tona::gpu::inkling
