// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prefill kernels of the latent MoE (prefill_moe_latent.h).
#include "backends/hip/kernels/prefill_dev.h"
#include "backends/hip/kernels/prefill_split.h"
#include "backends/hip/models/nemotron_h/prefill_moe_latent.h"

namespace tona::gpu {

namespace {

struct Half4 {
    _Float16 x, y, z, w;
};

__device__ __forceinline__ _Float16 relu2_h(float v) { return (_Float16)(v > 0.0f ? v * v : 0.0f); }

__global__ void k_relu2_16_v4(Relu2Args a) {
    const auto& [u, act, row0, rows, ff] = a;
    const int64_t n4 = (rows * ff) >> 2;
    const int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    if (i >= n4) return;
    const int64_t j = ((row0 * ff) >> 2) + i;
    const float4 v = reinterpret_cast<const float4*>(u)[j];
    reinterpret_cast<Half4*>(act)[j] = {relu2_h(v.x), relu2_h(v.y), relu2_h(v.z), relu2_h(v.w)};
}

__global__ void k_relu2_16(Relu2Args a) {
    const auto& [u, act, row0, rows, ff] = a;
    const int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    if (i >= rows * ff) return;
    const int64_t j = row0 * ff + i;
    const float v = u[j];
    act[j] = (_Float16)(v > 0.0f ? v * v : 0.0f);
}

__global__ void k_moe_sum_latent_v4(LatentSumArgs a) {
    const auto& [out, rowmap, sw, y, n, width, ne] = a;
    const int w4 = width >> 2;
    const int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    if (i >= (int64_t)n * w4) return;
    const int t = (int)(i / w4), k4 = (int)(i % w4);
    float4 s = {0.0f, 0.0f, 0.0f, 0.0f};
    const float4* const out4 = reinterpret_cast<const float4*>(out);
    for (int r = 0; r < ne; r++) {
        const float wt = sw[(int64_t)t * ne + r];
        const float4 o = out4[(int64_t)rowmap[(int64_t)t * ne + r] * w4 + k4];
        s.x += wt * o.x, s.y += wt * o.y, s.z += wt * o.z, s.w += wt * o.w;
    }
    reinterpret_cast<Half4*>(y)[i] = {(_Float16)s.x, (_Float16)s.y, (_Float16)s.z, (_Float16)s.w};
}

__global__ void k_moe_sum_latent(LatentSumArgs a) {
    const auto& [out, rowmap, sw, y, n, width, ne] = a;
    const int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    if (i >= (int64_t)n * width) return;
    const int64_t t = i / width, k = i % width;
    float s = 0;
    for (int r = 0; r < ne; r++) s += sw[t * ne + r] * out[(int64_t)rowmap[t * ne + r] * width + k];
    y[i] = (_Float16)s;
}

__global__ void k_f32_to_f16_v4(const float4* src, Half4* dst, int64_t n4) {
    const int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    if (i >= n4) return;
    const float4 v = src[i];
    dst[i] = {(_Float16)v.x, (_Float16)v.y, (_Float16)v.z, (_Float16)v.w};
}

__global__ void k_f32_to_f16(const float* src, _Float16* dst, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    if (i < n) dst[i] = (_Float16)src[i];
}

__global__ void k_add_into_v4(float4* y, const float4* a, int64_t n4) {
    const int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    if (i >= n4) return;
    const float4 yv = y[i], av = a[i];
    y[i] = {yv.x + av.x, yv.y + av.y, yv.z + av.z, yv.w + av.w};
}

__global__ void k_add_into(float* y, const float* a, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    if (i < n) y[i] += a[i];
}

}  // namespace

void launch_relu2_16(const Relu2Args& a, hipStream_t st) {
    if ((a.ff & 3) == 0) {
        k_relu2_16_v4<<<blocks_for((a.rows * a.ff) >> 2), TPB, 0, st>>>(a);
        return;
    }
    k_relu2_16<<<blocks_for(a.rows * a.ff), TPB, 0, st>>>(a);
}

void launch_moe_sum_latent(const LatentSumArgs& a, hipStream_t st) {
    for_row_pieces(a.n, [&](int t0, int m) {
        LatentSumArgs b = a;  // out stays: rowmap holds absolute rows of it
        b.rowmap += (int64_t)t0 * a.ne, b.sw += (int64_t)t0 * a.ne, b.y += (int64_t)t0 * a.width, b.n = m;
        if ((a.width & 3) == 0)
            k_moe_sum_latent_v4<<<blocks_for(((int64_t)m * a.width) >> 2), TPB, 0, st>>>(b);
        else
            k_moe_sum_latent<<<blocks_for((int64_t)m * a.width), TPB, 0, st>>>(b);
    });
}

void launch_f32_to_f16(const float* src, _Float16* dst, int64_t n, hipStream_t st) {
    if ((n & 3) == 0) {
        k_f32_to_f16_v4<<<blocks_for(n >> 2), TPB, 0, st>>>(reinterpret_cast<const float4*>(src),
                                                            reinterpret_cast<Half4*>(dst), n >> 2);
        return;
    }
    k_f32_to_f16<<<blocks_for(n), TPB, 0, st>>>(src, dst, n);
}

void launch_add_into(float* y, const float* a, int64_t n, hipStream_t st) {
    if ((n & 3) == 0) {
        k_add_into_v4<<<blocks_for(n >> 2), TPB, 0, st>>>(reinterpret_cast<float4*>(y),
                                                          reinterpret_cast<const float4*>(a), n >> 2);
        return;
    }
    k_add_into<<<blocks_for(n), TPB, 0, st>>>(y, a, n);
}

}  // namespace tona::gpu
