// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deterministic MoE fixed-point device helpers and host launch declarations (kernels/tu/moe_ops.cu).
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

void launch_silu_mul_det(const float* g, const float* u, float* o, int n, cudaStream_t st);
void launch_wait_host_flag(const volatile int* flag, int target, uint64_t wait_ns, volatile int* timed_out,
                           cudaStream_t st);
void launch_moe_combine(const MoeCombineArgs& a, int nb, cudaStream_t st);

}  // namespace tona::cuda::kern
