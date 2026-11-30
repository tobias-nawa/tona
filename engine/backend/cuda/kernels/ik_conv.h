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
};

static __global__ void k_ik_short_conv(IkConvArgs a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.channels) return;
    float win[kIkMaxTaps];  // win[0] oldest ... win[taps-1] the current input
    for (int i = 0; i < a.taps - 1; ++i) win[i] = a.hist[(int64_t)i * a.channels + c];
    const int per_head = a.channels / a.n_heads;
    for (int t = 0; t < a.n_tok; ++t) {
        const float xv = a.x[(int64_t)t * a.channels + c];
        win[a.taps - 1] = xv;
        float acc = 0.0f;
        for (int i = 0; i < a.taps; ++i) acc = __fadd_rn(acc, __fmul_rn(win[i], a.w[(int64_t)c * a.taps + i]));
        if (a.dyn) {
            const float* d = a.dyn + ((int64_t)t * a.n_heads + c / per_head) * a.taps;
            for (int lag = 0; lag < a.taps; ++lag) acc = __fadd_rn(acc, __fmul_rn(win[a.taps - 1 - lag], d[lag]));
        }
        a.out[(int64_t)t * a.channels + c] = __fmul_rn(__fadd_rn(xv, acc), a.factor);
        for (int i = 0; i + 1 < a.taps; ++i) win[i] = win[i + 1];
    }
    for (int i = 0; i < a.taps - 1; ++i) a.hist[(int64_t)i * a.channels + c] = win[i];
}

inline void launch_ik_short_conv(const IkConvArgs& a, cudaStream_t s) {
    const int threads = 128;
    k_ik_short_conv<<<(a.channels + threads - 1) / threads, threads, 0, s>>>(a);
}

}  // namespace tona::cuda
