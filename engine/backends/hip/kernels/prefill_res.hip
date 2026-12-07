// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prefill residual step of the plain residual stream (prefill_res.h).
#include "backends/hip/kernels/prefill_dev.h"
#include "backends/hip/kernels/prefill_res.h"

namespace tona::gpu {

namespace {

struct Half4 {
    _Float16 x, y, z, w;
};

// Vectorized float4 fused residual add + RMSNorm -> f16 (bit-identical to scalar k_res_norm16).
// Keeps updated R in registers when d <= 4096 to avoid re-reading R on the second pass.
__global__ void __launch_bounds__(TPB) k_res_norm16_v4(ResNorm16Args a) {
    constexpr int MAX_Q = 4;  // 4 * 256 * 4 = 4096 floats
    __shared__ float red[TPB / WAVE];
    const int64_t t = blockIdx.x, base4 = t * (a.d >> 2);
    const int d4 = a.d >> 2, tid = (int)threadIdx.x;
    float4* const r4 = reinterpret_cast<float4*>(a.R) + base4;
    const float4* const y4 = a.y ? reinterpret_cast<const float4*>(a.y) + base4 : nullptr;
    const float4* const y24 = a.y2 ? reinterpret_cast<const float4*>(a.y2) + base4 : nullptr;
    float4 cached[MAX_Q];
    float ss = 0.0f;
    for (int q = 0, i = tid; i < d4; i += TPB, q++) {
        float4 v = r4[i];
        if (y4) {
            float4 dy = y4[i];
            if (y24) {
                const float4 d2 = y24[i];
                dy = {dy.x + d2.x, dy.y + d2.y, dy.z + d2.z, dy.w + d2.w};
            }
            v = {v.x + dy.x, v.y + dy.y, v.z + dy.z, v.w + dy.w};
            r4[i] = v;
        }
        if (q < MAX_Q) cached[q] = v;
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    if (!a.w || !a.xn) return;
    const float scale = rsqrtf(block_sum256(ss, red) / (float)a.d + a.eps);
    const float4* const w4 = reinterpret_cast<const float4*>(a.w);
    Half4* const xn4 = reinterpret_cast<Half4*>(a.xn) + base4;
    for (int q = 0, i = tid; i < d4; i += TPB, q++) {
        const float4 v = (q < MAX_Q) ? cached[q] : r4[i];
        const float4 w = w4[i];
        xn4[i] = {(_Float16)(v.x * scale * w.x), (_Float16)(v.y * scale * w.y), (_Float16)(v.z * scale * w.z),
                  (_Float16)(v.w * scale * w.w)};
    }
}

__global__ void __launch_bounds__(TPB) k_res_norm16(ResNorm16Args a) {
    __shared__ float red[TPB / WAVE];
    const int64_t t = blockIdx.x, base = t * a.d;
    float ss = 0;
    for (int i = threadIdx.x; i < a.d; i += TPB) {
        const float dy = a.y ? (a.y[base + i] + (a.y2 ? a.y2[base + i] : 0.0f)) : 0.0f;
        const float v = a.R[base + i] + dy;
        if (a.y) a.R[base + i] = v;
        ss += v * v;
    }
    if (!a.w) return;
    const float scale = rsqrtf(block_sum256(ss, red) / a.d + a.eps);
    // Written by this thread above (same index), so no barrier is needed; the value is still in the cache
    for (int i = threadIdx.x; i < a.d; i += TPB) {
        const float o = a.R[base + i] * scale * a.w[i];
        if (a.xn) a.xn[base + i] = (_Float16)o;
    }
}

}  // namespace

void launch_res_norm16(const ResNorm16Args& a, int n_tokens, hipStream_t st) {
    if ((a.d & 3) == 0) {
        k_res_norm16_v4<<<n_tokens, TPB, 0, st>>>(a);
        return;
    }
    k_res_norm16<<<n_tokens, TPB, 0, st>>>(a);
}

}  // namespace tona::gpu
