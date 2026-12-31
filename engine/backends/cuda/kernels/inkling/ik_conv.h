// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling short convolution (K, V, attention output and MoE output): a causal depthwise convolution with a residual,
// per channel one thread that walks the tokens of the call in order. The last taps-1 inputs live in a register window,
// so the result of a token never depends on how many tokens share the call (width bit-identity). Plain multiplies and
// adds (no contraction into fma), in the order of the CPU reference (ref::short_conv).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace tona::cuda {

constexpr int kIkMaxTaps = 8;

struct IkConvArgs {
    const float* x;    // [n_tok][channels]
    float* out;        // [n_tok][channels]
    float* hist;       // [taps-1][channels], oldest first; replaced by the last taps-1 inputs of the call
    const float* w;    // [channels][taps]
    const float* dyn;  // [n_tok][n_heads][taps] input-dependent taps (lag 0 = the newest input), or null
    int channels, taps, n_tok, n_heads;
    float factor;  // 1 / sqrt(taps_factor * taps + 1)
    // Fused neighbours (all null: plain convolution). add: [n_tok][channels] added to the result (the residual).
    // ey, wts, n_used: the input is the weighted sum of n_used expert outputs [n_tok][n_used][channels] in routing
    // order (the MoE combine) instead of x.
    const float* add = nullptr;
    const float *ey = nullptr, *wts = nullptr;
    int n_used = 0;
    // Narrow passes (n_tok <= 8): optional trail [taps - 1 + n_tok][channels] storing old hist + call inputs so
    // partial-commit rollback copies trail[m .. m + taps - 2] -> hist without re-running the forward pass.
    float* trail = nullptr;
};

// The input of the convolution at token t of the call: x, or the weighted sum of the expert outputs
__device__ inline float ik_conv_input(const IkConvArgs& a, int t, int c) {
    if (!a.ey) return a.x[(int64_t)t * a.channels + c];
    float xv = 0.0f;
    const int64_t base = (int64_t)t * a.n_used;
    for (int u = 0; u < a.n_used; ++u)
        xv = __fadd_rn(xv, __fmul_rn(a.wts[base + u], a.ey[(base + u) * a.channels + c]));
    return xv;
}

// The input at token t of the call, or the history for t < 0
__device__ inline float ik_conv_before(const IkConvArgs& a, int t, int c) {
    return t < 0 ? a.hist[(int64_t)(t + a.taps - 1) * a.channels + c] : ik_conv_input(a, t, c);
}

constexpr int kIkConvTile = 32;  // tokens per block of a wide call

static __device__ __forceinline__ float ik_conv_step(const IkConvArgs& a, const float* win, int t, int c,
                                                     int per_head) {
    float acc = 0.0f;
    for (int i = 0; i < a.taps; ++i) acc = __fadd_rn(acc, __fmul_rn(win[i], a.w[(int64_t)c * a.taps + i]));
    if (a.dyn) {
        const float* d = a.dyn + ((int64_t)t * a.n_heads + c / per_head) * a.taps;
        for (int lag = 0; lag < a.taps; ++lag) acc = __fadd_rn(acc, __fmul_rn(win[a.taps - 1 - lag], d[lag]));
    }
    const float r = __fmul_rn(__fadd_rn(win[a.taps - 1], acc), a.factor);
    return a.add ? __fadd_rn(r, a.add[(int64_t)t * a.channels + c]) : r;
}

static __device__ __forceinline__ void ik_conv_trail(const IkConvArgs& a, int row, int c, float val) {
    if (a.trail) a.trail[(int64_t)row * a.channels + c] = val;
}

// grid (channel blocks, tiles): a call of up to 8 tokens is one tile (the window carries on from the history); in a
// wide call tile k > 0 starts from the inputs before it (a convolution has no recurrence), and tile 0, which alone
// reads the history, also writes the new one
static __global__ void k_ik_short_conv(IkConvArgs a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.channels) return;
    const bool wide = a.n_tok > 8;
    const int t0 = wide ? blockIdx.y * kIkConvTile : 0, t1 = wide ? min(t0 + kIkConvTile, a.n_tok) : a.n_tok;
    float win[kIkMaxTaps];  // win[0] oldest ... win[taps-1] the current input
    for (int i = 0; i < a.taps - 1; ++i) {
        win[i] = ik_conv_before(a, t0 - (a.taps - 1) + i, c);
        ik_conv_trail(a, i, c, win[i]);
    }
    const int per_head = a.channels / a.n_heads;
    for (int t = t0; t < t1; ++t) {
        win[a.taps - 1] = ik_conv_input(a, t, c);
        ik_conv_trail(a, a.taps - 1 + t, c, win[a.taps - 1]);
        a.out[(int64_t)t * a.channels + c] = ik_conv_step(a, win, t, c, per_head);
        for (int i = 0; i + 1 < a.taps; ++i) win[i] = win[i + 1];
    }
    if (wide && blockIdx.y != 0) return;
    for (int i = 0; i < a.taps - 1; ++i)  // the last taps - 1 inputs of the call
        a.hist[(int64_t)i * a.channels + c] = wide ? ik_conv_input(a, a.n_tok - (a.taps - 1) + i, c) : win[i];
}

inline void launch_ik_short_conv(const IkConvArgs& a, cudaStream_t s) {
    const int threads = 128;
    const int tiles = a.n_tok > 8 ? (a.n_tok + kIkConvTile - 1) / kIkConvTile : 1;
    k_ik_short_conv<<<dim3((a.channels + threads - 1) / threads, tiles), threads, 0, s>>>(a);
}

}  // namespace tona::cuda
