// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deterministic MoE expert activation, fixed-point placement-invariant combine, and bounded host-flag wait.
// Bit-exact match to engine/cpu/detmath.h so GPU resident experts and CPU offloaded experts sum identically.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace tona::cuda::kern {

__device__ __forceinline__ float det_exp(float x) {
    if (!(x < 88.0f)) return (x != x) ? x : INFINITY;
    if (x < -87.0f) return 0.0f;
    const float k = rintf(__fmul_rn(x, 1.44269504f));
    float r = fmaf(-k, 0.693359375f, x);
    r = fmaf(-k, -2.12194440e-4f, r);
    float p = 1.9875691500e-4f;
    p = fmaf(p, r, 1.3981999507e-3f);
    p = fmaf(p, r, 8.3334519073e-3f);
    p = fmaf(p, r, 4.1665795894e-2f);
    p = fmaf(p, r, 1.6666665459e-1f);
    p = fmaf(p, r, 5.0000001201e-1f);
    const float y = __fadd_rn(fmaf(p, __fmul_rn(r, r), r), 1.0f);
    const float pow2k = __int_as_float((static_cast<int32_t>(k) + 127) << 23);
    return __fmul_rn(y, pow2k);
}

__device__ __forceinline__ float det_silu(float x) { return __fdiv_rn(x, __fadd_rn(1.0f, det_exp(-x))); }

__device__ __forceinline__ int64_t det_to_fix(float v) {
    const float s = fminf(fmaxf(__fmul_rn(v, 0x1p36f), -0x1p62f), 0x1p62f);
    return static_cast<int64_t>(rintf(s));
}

__device__ __forceinline__ float det_from_fix(int64_t a) {
    return static_cast<float>(static_cast<double>(a) * 0x1p-36);
}

static __global__ void k_silu_mul_det(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ o,
                                      int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = __fmul_rn(det_silu(g[i]), u[i]);
}

// Bounded GPU wait on a pinned host flag (Proposal D5 watchdog safety).
// Exits cleanly and sets *timed_out = 1 if %globaltimer exceeds wait_ns before *flag >= target.
static __global__ void k_wait_host_flag(const volatile int* flag, int target, uint64_t wait_ns,
                                        volatile int* timed_out) {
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

struct MoeCombineArgs {
    float* residual;
    const float* exp_down;     // [n_work, d] (resident: [nb * n_used, d]; offload: [n_gpu_work, d])
    const float* exp_w;        // [nb, n_used]
    const int* tok_map;        // nullptr (resident) or [nb, n_used] work_idx on GPU (-1 = CPU miss)
    const int64_t* cpu_fix;    // nullptr (resident) or [nb, d] fixed-point sum from tona::cpu::experts_ffn_fix
    const float* sh_down;      // [nb, d]
    const float* sh_gate_inp;  // [d]
    const float* x_norm;       // [nb, d]
    int d;
    int n_used;
    bool overwrite = false;
};

// Grid: nb blocks of 256 threads. Sums GPU hits + CPU misses in int64 fixed-point (det::to_fix/from_fix)
// so resident and CPU-offloaded runs are bitwise-identical regardless of expert cache placement.
static __global__ void k_moe_combine(MoeCombineArgs a) {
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

}  // namespace tona::cuda::kern
