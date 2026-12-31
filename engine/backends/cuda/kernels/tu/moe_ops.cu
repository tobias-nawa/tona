// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Compiled-once TU for deterministic MoE activation, fixed-point combine, and host-flag wait (moe_ops.h).
#include "backends/cuda/kernels/moe_ops.h"

namespace tona::cuda::kern {

namespace {

__global__ void k_silu_mul_det(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ o, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = __fmul_rn(det_silu(g[i]), u[i]);
}

// Bounded GPU wait on a pinned host flag (Proposal D5 watchdog safety).
// Exits cleanly and sets *timed_out = 1 if %globaltimer exceeds wait_ns before *flag >= target.
__global__ void k_wait_host_flag(const volatile int* flag, int target, uint64_t wait_ns, volatile int* timed_out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint64_t t0 = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (*flag < target) {
        uint64_t now = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - t0 >= wait_ns) {
            if (timed_out) *timed_out = 1;
            return;
        }
    }
}

// Grid: (nb, ceil(d/256)) blocks of 256 threads. Sums GPU hits + CPU misses in int64 fixed-point (det::to_fix/from_fix)
// so resident and CPU-offloaded runs are bitwise-identical regardless of expert cache placement.
__global__ void k_moe_combine(MoeCombineArgs a) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xb = a.x_norm + static_cast<int64_t>(b) * a.d;
    float gd = 0.0f;
    for (int i = tid; i < a.d; i += blockDim.x) gd = fmaf(a.sh_gate_inp[i], xb[i], gd);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) gd += __shfl_xor_sync(0xFFFFFFFFu, gd, off);
    __shared__ float wsum[8];
    if ((tid & 31) == 0) wsum[tid / 32] = gd;
    __syncthreads();
    __shared__ float s_gate;
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < blockDim.x / 32; ++k) tot += wsum[k];
        s_gate = 1.0f / (1.0f + expf(-tot));
    }
    __syncthreads();
    const float gate = s_gate;
    float* rb = a.residual + static_cast<int64_t>(b) * a.d;
    const float* sh = a.sh_down + static_cast<int64_t>(b) * a.d;
    const float* ew = a.exp_w + static_cast<int64_t>(b) * a.n_used;
    const int* tmap = a.tok_map ? (a.tok_map + static_cast<int64_t>(b) * a.n_used) : nullptr;
    const int64_t* cfix = a.cpu_fix ? (a.cpu_fix + static_cast<int64_t>(b) * a.d) : nullptr;
    const int i0 = blockIdx.y * blockDim.x + tid;
    const int stride = gridDim.y * blockDim.x;
    for (int i = i0; i < a.d; i += stride) {
        int64_t acc_fix = cfix ? cfix[i] : 0;
        for (int k = 0; k < a.n_used; ++k) {
            const int widx = tmap ? tmap[k] : (b * a.n_used + k);
            if (widx < 0) continue;
            acc_fix += det_to_fix(__fmul_rn(ew[k], a.exp_down[static_cast<int64_t>(widx) * a.d + i]));
        }
        const float out = det_from_fix(acc_fix) + sh[i] * gate;
        rb[i] = a.overwrite ? out : (rb[i] + out);
    }
}

}  // namespace

void launch_silu_mul_det(const float* g, const float* u, float* o, int n, cudaStream_t st) {
    k_silu_mul_det<<<(n + 255) / 256, 256, 0, st>>>(g, u, o, n);
}

void launch_wait_host_flag(const volatile int* flag, int target, uint64_t wait_ns, volatile int* timed_out,
                           cudaStream_t st) {
    k_wait_host_flag<<<1, 1, 0, st>>>(flag, target, wait_ns, timed_out);
}

void launch_moe_combine(const MoeCombineArgs& a, int nb, cudaStream_t st) {
    k_moe_combine<<<dim3(nb, (a.d + 255) / 256), 256, 0, st>>>(a);
}

}  // namespace tona::cuda::kern
