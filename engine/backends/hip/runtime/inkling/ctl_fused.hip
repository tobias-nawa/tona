// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The loop controller of one token in two launches instead of five (norm, down, gain and forget, mix). The ops are
// 8 to 9 us each whatever their bytes (research/measurements: per-op profile of a decode pass), so the count is the
// cost. Kernel 1 (block = one row of the down matrix) norms both inputs itself, which costs each block a read of 2 d
// floats from the L2, and leaves the gate vector; kernel 2 (wave = one channel) takes the gain and forget rows against
// the gate vector and writes the mixed state in place. The reduction orders differ from the separate kernels, so the
// result is checked against the oracle (rule 3), not bit-identical.
#include <cmath>

#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/reduce_dev.h"

namespace tona::gpu::inkling {

namespace {

constexpr int kThreads = 256;
constexpr int kMaxRank = 256;

__device__ inline float bf16_to_f32(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }

// Block r: gate[t][r] = down[r] . [rmsnorm(cur[t]); rmsnorm(msg[t])] for all t < tokens (<= 8), reading down once
__global__ void __launch_bounds__(kThreads) k_ctl_gate(CtlFused a) {
    const int d = a.d, T = a.tokens, ms = a.msg_stride ? a.msg_stride : d;
    float fa[8], fb[8], dot[8] = {};
    for (int t = 0; t < T; t++) {
        const float* cur = a.cur + (int64_t)t * d;
        const float* msg = a.msg + (int64_t)t * ms;
        float ss_a = 0, ss_b = 0;
        for (int i = threadIdx.x; i < d; i += kThreads) ss_a += cur[i] * cur[i], ss_b += msg[i] * msg[i];
        fa[t] = 1.0f / sqrtf(block_sum(ss_a) / d + a.eps);
        fb[t] = 1.0f / sqrtf(block_sum(ss_b) / d + a.eps);
    }
    const uint16_t* w = a.down + (int64_t)blockIdx.x * 2 * d;
    for (int i = threadIdx.x; i < d; i += kThreads) {
        const float wa = bf16_to_f32(w[i]), wb = bf16_to_f32(w[d + i]);
        for (int t = 0; t < T; t++)
            dot[t] += wa * (a.cur[(int64_t)t * d + i] * fa[t]) + wb * (a.msg[(int64_t)t * ms + i] * fb[t]);
    }
    for (int t = 0; t < T; t++) {
        const float sum = block_sum(dot[t]);
        if (threadIdx.x == 0) a.gate[(int64_t)t * a.rank + blockIdx.x] = sum;
    }
}

// Wave w of block b: channel i = b * 8 + w; reads gain/forget once for all t < tokens (<= 8)
__global__ void __launch_bounds__(kThreads) k_ctl_mix(CtlFused a) {
    __shared__ float gate[8 * kMaxRank];
    const int T = a.tokens, rank = a.rank, ms = a.msg_stride ? a.msg_stride : a.d;
    for (int idx = threadIdx.x; idx < T * rank; idx += kThreads) gate[idx] = a.gate[idx];
    __syncthreads();
    const int lane = threadIdx.x % kWave, i = blockIdx.x * (kThreads / kWave) + threadIdx.x / kWave;
    if (i >= a.d) return;
    const uint16_t *wg = a.gain + (int64_t)i * rank, *wf = a.forget + (int64_t)i * rank;
    float g[8] = {}, f[8] = {};
    for (int r = lane; r < rank; r += kWave) {
        const float wgv = bf16_to_f32(wg[r]), wfv = bf16_to_f32(wf[r]);
        for (int t = 0; t < T; t++) {
            const float gv = gate[t * rank + r];
            g[t] += wgv * gv, f[t] += wfv * gv;
        }
    }
    for (int t = 0; t < T; t++) {
        float gt = g[t], ft = f[t];
        for (int off = kWave / 2; off > 0; off /= 2) gt += __shfl_xor(gt, off, kWave), ft += __shfl_xor(ft, off, kWave);
        if (lane == 0) {
            float* cur = a.cur + (int64_t)t * a.d;
            const float* msg = a.msg + (int64_t)t * ms;
            cur[i] = (cur[i] - tanhf(ft) * cur[i]) + tanhf(gt) * msg[i];
        }
    }
}

__global__ void __launch_bounds__(kThreads) k_ctl_gate_batch(CtlBatch a) {
    const int j = blockIdx.y, d = a.d, T = a.tokens;
    const int64_t cs = a.cur_stride ? a.cur_stride : d, ms = a.msg_stride ? a.msg_stride : d;
    float fa[8], fb[8], dot[8] = {};
    for (int t = 0; t < T; t++) {
        const float* cur = a.cur[j] + (int64_t)t * cs;
        const float* msg = a.msg[j] + (int64_t)t * ms;
        float ss_a = 0, ss_b = 0;
        for (int i = threadIdx.x; i < d; i += kThreads) ss_a += cur[i] * cur[i], ss_b += msg[i] * msg[i];
        fa[t] = 1.0f / sqrtf(block_sum(ss_a) / d + a.eps);
        fb[t] = 1.0f / sqrtf(block_sum(ss_b) / d + a.eps);
    }
    const uint16_t* w = a.down[j] + (int64_t)blockIdx.x * 2 * d;
    for (int i = threadIdx.x; i < d; i += kThreads) {
        const float wa = bf16_to_f32(w[i]), wb = bf16_to_f32(w[d + i]);
        for (int t = 0; t < T; t++)
            dot[t] += wa * (a.cur[j][(int64_t)t * cs + i] * fa[t]) + wb * (a.msg[j][(int64_t)t * ms + i] * fb[t]);
    }
    for (int t = 0; t < T; t++) {
        const float sum = block_sum(dot[t]);
        if (threadIdx.x == 0) a.gate[((int64_t)j * T + t) * a.rank + blockIdx.x] = sum;
    }
}

__global__ void __launch_bounds__(kThreads) k_ctl_mix_batch(CtlBatch a) {
    __shared__ float gate[8 * kMaxRank];
    const int j = blockIdx.y, T = a.tokens, rank = a.rank;
    const int64_t cs = a.cur_stride ? a.cur_stride : a.d, ms = a.msg_stride ? a.msg_stride : a.d;
    const float* gsrc = a.gate + (int64_t)j * T * rank;
    for (int r = threadIdx.x; r < T * rank; r += kThreads) gate[r] = gsrc[r];
    __syncthreads();
    const int lane = threadIdx.x % kWave, i = blockIdx.x * (kThreads / kWave) + threadIdx.x / kWave;
    if (i >= a.d) return;
    const uint16_t *wg = a.gain[j] + (int64_t)i * rank, *wf = a.forget[j] + (int64_t)i * rank;
    float g[8] = {}, f[8] = {};
    for (int r = lane; r < rank; r += kWave) {
        const float wgv = bf16_to_f32(wg[r]), wfv = bf16_to_f32(wf[r]);
        for (int t = 0; t < T; t++) {
            const float gv = gate[t * rank + r];
            g[t] += wgv * gv, f[t] += wfv * gv;
        }
    }
    for (int t = 0; t < T; t++) {
        float gt = g[t], ft = f[t];
        for (int off = kWave / 2; off > 0; off /= 2) gt += __shfl_xor(gt, off, kWave), ft += __shfl_xor(ft, off, kWave);
        if (lane == 0) {
            const float c = a.cur[j][(int64_t)t * cs + i];
            a.out[j][(int64_t)t * a.d + i] = (c - tanhf(ft) * c) + tanhf(gt) * a.msg[j][(int64_t)t * ms + i];
        }
    }
}

}  // namespace

void ctl_fused(const CtlFused& a, hipStream_t s) {
    hipLaunchKernelGGL(k_ctl_gate, dim3(a.rank), dim3(kThreads), 0, s, a);
    hipLaunchKernelGGL(k_ctl_mix, dim3((a.d + 7) / 8), dim3(kThreads), 0, s, a);
}

void ctl_fused_batch(const CtlBatch& a, hipStream_t s) {
    hipLaunchKernelGGL(k_ctl_gate_batch, dim3(a.rank, a.n_ctl), dim3(kThreads), 0, s, a);
    hipLaunchKernelGGL(k_ctl_mix_batch, dim3((a.d + 7) / 8, a.n_ctl), dim3(kThreads), 0, s, a);
}

bool ctl_fused_supported(int rank) { return rank <= kMaxRank; }

}  // namespace tona::gpu::inkling
