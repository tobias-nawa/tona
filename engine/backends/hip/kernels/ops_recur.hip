// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Recurrent, hyper-connection, and PLE small GPU operations split from ops.hip for parallel HIP compilation.
#include <cmath>

#include "backends/hip/kernels/ops.h"
#include "backends/hip/kernels/ops_dev.h"

namespace tona::gpu::ops {

namespace {

__global__ void k_hc_mix(const float* xn, const float* gate, float* mixed, int hc, int d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float s = 0;
    for (int c = 0; c < hc; c++) s += xn[c * d + i] * sigm(gate[c * d + i]);
    mixed[i] = s / hc;
}

__global__ void k_hc_combine(float* R, const float* y, const float* inject, int hc, int d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc * d) return;
    R[i] += y[i % d] * 2.0f * sigm(inject[i / d] / hc);
}

__global__ void k_broadcast(float* R, const float* e, int hc, int d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hc * d) R[i] = e[i % d];
}

__global__ void k_dn_conv(DnConvArgs a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.ch) return;
    const int K = a.K, H = K - 1;
    float acc = 0;
    // Tap k (0..K-2) reads K-1-k positions back; the slot of position p is p mod H
    for (int k = 0; k < H; k++) {
        const int64_t p = a.pos - (H - k);
        acc += a.w[c * K + k] * (p >= 0 ? a.state[((p % H + H) % H) * a.ch + c] : 0.0f);
    }
    acc += a.w[c * K + H] * a.qkv[c];
    a.state[(a.pos % H) * a.ch + c] = a.qkv[c];
    a.out[c] = silu_f(acc);
}

__global__ void k_l2norm_heads(float* x, int dim, float eps) {
    float* h = x + (int64_t)blockIdx.x * dim;
    float ss = 0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += h[i] * h[i];
    const float scale = rsqrtf(block_sum(ss) / dim + eps / dim) * rsqrtf((float)dim);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) h[i] *= scale;
}

// Arguments of k_dn_recur: the wrapper's DnRecurArgs without nv (the grid size)
struct DnRecurKernelArgs {
    const float *q, *k, *v, *b, *a, *dt_bias, *A, *w_norm, *z;
    float *state, *o;
    int nk, S;
    float eps;
};

// One block per V head j, one thread per v row; state st[k*S + v] (contiguous over v: coalesced accesses)
__global__ void k_dn_recur(DnRecurKernelArgs p) {
    extern __shared__ float sh[];
    const int S = p.S;
    float* ks = sh;
    float* qs = sh + S;
    const int j = blockIdx.x, vi = threadIdx.x;
    const int kh = j % p.nk;  // GGUF: V head j uses K head j mod nk
    if (vi < S) {
        ks[vi] = p.k[kh * S + vi];
        qs[vi] = p.q[kh * S + vi];
    }
    __syncthreads();
    const float beta = sigm(p.b[j]);
    const float xa = p.a[j] + p.dt_bias[j];
    const float sp = xa > 20.0f ? xa : log1pf(expf(xa));
    const float alpha = expf(sp * p.A[j]);
    float* st = p.state + (int64_t)j * S * S;
    float out = 0;
    if (vi < S) {
        float sk = 0;
        for (int ki = 0; ki < S; ki++) {
            const float s0 = st[ki * S + vi] * alpha;
            st[ki * S + vi] = s0;
            sk += s0 * ks[ki];
        }
        const float dlt = (p.v[j * S + vi] - sk) * beta;
        for (int ki = 0; ki < S; ki++) {
            const float s1 = st[ki * S + vi] + ks[ki] * dlt;
            st[ki * S + vi] = s1;
            out += s1 * qs[ki];
        }
        out *= rsqrtf((float)S);
    }
    const float ss = block_sum(vi < S ? out * out : 0.0f);
    if (vi < S) {
        const float scale = rsqrtf(ss / S + p.eps);
        p.o[j * S + vi] = out * scale * p.w_norm[vi] * sigm(p.z[j * S + vi]);
    }
}

struct PleGateKernelArgs {
    const float *R, *key, *val, *w_key, *w_query, *w_conv;
    float *gated, *normed;
    int d;
    float eps;
};

// One block per stream c: normalize key/query, gate, gated = val * gate_c, then normalize with w_conv
__global__ void k_ple_gate(PleGateKernelArgs a) {
    const int c = blockIdx.x, d = a.d;
    const float* kc = a.key + (int64_t)c * d;
    const float* rc = a.R + (int64_t)c * d;
    float sk = 0, sq = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x) sk += kc[i] * kc[i], sq += rc[i] * rc[i];
    const float fk = rsqrtf(block_sum(sk) / d + a.eps), fq = rsqrtf(block_sum(sq) / d + a.eps);
    float dot = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x)
        dot += (kc[i] * fk * a.w_key[c * d + i]) * (rc[i] * fq * a.w_query[c * d + i]);
    const float s = block_sum(dot) * rsqrtf((float)d);
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sgn = (float)((s > 0) - (s < 0));
    const float gate = sigm(sgn * mag);
    float sg = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float g = a.val[i] * gate;
        a.gated[c * d + i] = g;
        sg += g * g;
    }
    const float fg = rsqrtf(block_sum(sg) / d + a.eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x)
        a.normed[c * d + i] = a.gated[c * d + i] * fg * a.w_conv[c * d + i];
}

struct PleConvKernelArgs {
    float* R;
    const float *gated, *normed, *w;
    float* hist;
    int n, K, dil;
    int64_t pos;
};

// One channel per thread: taps at p, p-dil, ..., p-(K-1)*dil; ring buffer hist with (K-1)*dil slots, slot p mod H
__global__ void k_ple_conv(PleConvKernelArgs a) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= a.n) return;
    const int K = a.K, H = (K - 1) * a.dil;
    float acc = 0;
    for (int k = 0; k < K; k++) {
        const int back = (K - 1 - k) * a.dil;
        float x;
        if (back == 0)
            x = a.normed[ch];
        else {
            const int64_t p = a.pos - back;
            x = p >= 0 ? a.hist[(p % H) * (int64_t)a.n + ch] : 0.0f;
        }
        acc += a.w[ch * K + k] * x;
    }
    a.hist[(a.pos % H) * (int64_t)a.n + ch] = a.normed[ch];  // slot of pos - H was read above
    a.R[ch] += a.gated[ch] + silu_f(acc);
}

}  // namespace

void hc_mix(const float* xn, const float* gate, float* mixed, int hc, int d, hipStream_t s) {
    hipLaunchKernelGGL(k_hc_mix, dim3(blocks(d)), dim3(256), 0, s, xn, gate, mixed, hc, d);
}
void hc_combine(float* R, const float* y, const float* inject, int hc, int d, hipStream_t s) {
    hipLaunchKernelGGL(k_hc_combine, dim3(blocks(hc * d)), dim3(256), 0, s, R, y, inject, hc, d);
}
void broadcast_rows(float* R, const float* e, int hc, int d, hipStream_t s) {
    hipLaunchKernelGGL(k_broadcast, dim3(blocks(hc * d)), dim3(256), 0, s, R, e, hc, d);
}
void dn_conv(const DnConvArgs& a, hipStream_t s) {
    hipLaunchKernelGGL(k_dn_conv, dim3(blocks(a.ch)), dim3(256), 0, s, a);
}
void l2norm_heads(float* x, int heads, int dim, float eps, hipStream_t s) {
    hipLaunchKernelGGL(k_l2norm_heads, dim3(heads), dim3(128), 0, s, x, dim, eps);
}
void dn_recur(const DnRecurArgs& a, hipStream_t s) {
    const int threads = (a.S + WAVE - 1) / WAVE * WAVE;
    const DnRecurKernelArgs p{a.q, a.k, a.v, a.b, a.a, a.dt_bias, a.A, a.w_norm, a.z, a.state, a.o, a.nk, a.S, a.eps};
    hipLaunchKernelGGL(k_dn_recur, dim3(a.nv), dim3(threads), 2 * a.S * sizeof(float), s, p);
}
void ple_apply(const PleArgs& a, hipStream_t s) {
    float* gated = a.scratch;
    float* normed = a.scratch + (int64_t)a.hc * a.d;
    const PleGateKernelArgs gate{a.R, a.key, a.val, a.w_key, a.w_query, a.w_conv_norm, gated, normed, a.d, a.eps};
    hipLaunchKernelGGL(k_ple_gate, dim3(a.hc), dim3(256), 0, s, gate);
    const PleConvKernelArgs conv{a.R, gated, normed, a.conv_w, a.hist, a.hc * a.d, a.K, a.dil, a.pos};
    hipLaunchKernelGGL(k_ple_conv, dim3(blocks(a.hc * a.d)), dim3(256), 0, s, conv);
}

}  // namespace tona::gpu::ops
