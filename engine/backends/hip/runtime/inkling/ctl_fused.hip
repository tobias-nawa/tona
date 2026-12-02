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

// Block r: gate[r] = down[r] . [rmsnorm(cur); rmsnorm(msg)]
__global__ void __launch_bounds__(kThreads) k_ctl_gate(CtlFused a) {
    const int d = a.d;
    float ss_a = 0, ss_b = 0;
    for (int i = threadIdx.x; i < d; i += kThreads) ss_a += a.cur[i] * a.cur[i], ss_b += a.msg[i] * a.msg[i];
    const float fa = 1.0f / sqrtf(block_sum(ss_a) / d + a.eps), fb = 1.0f / sqrtf(block_sum(ss_b) / d + a.eps);
    const uint16_t* w = a.down + (int64_t)blockIdx.x * 2 * d;
    float dot = 0;
    for (int i = threadIdx.x; i < d; i += kThreads)
        dot += bf16_to_f32(w[i]) * (a.cur[i] * fa) + bf16_to_f32(w[d + i]) * (a.msg[i] * fb);
    const float sum = block_sum(dot);
    if (threadIdx.x == 0) a.gate[blockIdx.x] = sum;
}

// Wave w of block b: channel i = b * 8 + w; cur[i] = (cur - tanh(forget) cur) + tanh(gain) msg
__global__ void __launch_bounds__(kThreads) k_ctl_mix(CtlFused a) {
    __shared__ float gate[kMaxRank];
    for (int r = threadIdx.x; r < a.rank; r += kThreads) gate[r] = a.gate[r];
    __syncthreads();
    const int lane = threadIdx.x % kWave, i = blockIdx.x * (kThreads / kWave) + threadIdx.x / kWave;
    if (i >= a.d) return;
    const uint16_t *wg = a.gain + (int64_t)i * a.rank, *wf = a.forget + (int64_t)i * a.rank;
    float g = 0, f = 0;
    for (int r = lane; r < a.rank; r += kWave) g += bf16_to_f32(wg[r]) * gate[r], f += bf16_to_f32(wf[r]) * gate[r];
    for (int off = kWave / 2; off > 0; off /= 2) g += __shfl_xor(g, off, kWave), f += __shfl_xor(f, off, kWave);
    if (lane == 0) a.cur[i] = (a.cur[i] - tanhf(f) * a.cur[i]) + tanhf(g) * a.msg[i];
}

__global__ void __launch_bounds__(kThreads) k_ctl_gate_batch(CtlBatch a) {
    const int j = blockIdx.y, d = a.d;
    const float *cur = a.cur[j], *msg = a.msg[j];
    float ss_a = 0, ss_b = 0;
    for (int i = threadIdx.x; i < d; i += kThreads) ss_a += cur[i] * cur[i], ss_b += msg[i] * msg[i];
    const float fa = 1.0f / sqrtf(block_sum(ss_a) / d + a.eps), fb = 1.0f / sqrtf(block_sum(ss_b) / d + a.eps);
    const uint16_t* w = a.down[j] + (int64_t)blockIdx.x * 2 * d;
    float dot = 0;
    for (int i = threadIdx.x; i < d; i += kThreads)
        dot += bf16_to_f32(w[i]) * (cur[i] * fa) + bf16_to_f32(w[d + i]) * (msg[i] * fb);
    const float sum = block_sum(dot);
    if (threadIdx.x == 0) a.gate[(int64_t)j * a.rank + blockIdx.x] = sum;
}

__global__ void __launch_bounds__(kThreads) k_ctl_mix_batch(CtlBatch a) {
    __shared__ float gate[kMaxRank];
    const int j = blockIdx.y;
    const float* gsrc = a.gate + (int64_t)j * a.rank;
    for (int r = threadIdx.x; r < a.rank; r += kThreads) gate[r] = gsrc[r];
    __syncthreads();
    const int lane = threadIdx.x % kWave, i = blockIdx.x * (kThreads / kWave) + threadIdx.x / kWave;
    if (i >= a.d) return;
    const uint16_t *wg = a.gain[j] + (int64_t)i * a.rank, *wf = a.forget[j] + (int64_t)i * a.rank;
    float g = 0, f = 0;
    for (int r = lane; r < a.rank; r += kWave) g += bf16_to_f32(wg[r]) * gate[r], f += bf16_to_f32(wf[r]) * gate[r];
    for (int off = kWave / 2; off > 0; off /= 2) g += __shfl_xor(g, off, kWave), f += __shfl_xor(f, off, kWave);
    if (lane == 0) {
        const float c = a.cur[j][i];
        a.out[j][i] = (c - tanhf(f) * c) + tanhf(g) * a.msg[j][i];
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
