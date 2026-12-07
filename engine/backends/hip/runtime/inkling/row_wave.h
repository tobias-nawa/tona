// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One-wave-per-row clip and RMSNorm kernels for Inkling-2-Mini (n <= 128, n % 4 == 0): replaces 256-thread blocks
// where 87-98 % of threads sat idle during prefill Q/K/V/R clip and V RMSNorm. Included by runtime/inkling/kernels.hip.
#pragma once

namespace tona::gpu::inkling {
namespace {

constexpr int kWaveRowsPerBlk = kThreads / kWave;

__device__ __forceinline__ float wave_sum_32(float v) {
    for (int off = kWave / 2; off > 0; off /= 2) v += __shfl_xor(v, off, kWave);
    return v;
}

__global__ void __launch_bounds__(kThreads) k_clip_rows_wave(ClipRows a) {
    const int row = (int)blockIdx.x * kWaveRowsPerBlk + (int)(threadIdx.x / kWave);
    if (row >= a.rows) return;
    const int lane = (int)(threadIdx.x % kWave), n4 = a.n >> 2;
    float4* const x4 = reinterpret_cast<float4*>(a.x + (int64_t)row * a.n);
    const float4* const s4 =
        a.scale ? reinterpret_cast<const float4*>(a.scale + (int64_t)(row % a.period) * a.n) : nullptr;
    float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
    float ss = 0.0f;
    if (lane < n4) {
        v = x4[lane];
        if (s4) {
            const float4 sv = s4[lane];
            v = {v.x * sv.x, v.y * sv.y, v.z * sv.z, v.w * sv.w};
        }
        ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float f = a.t / fmaxf(sqrtf(wave_sum_32(ss)), a.t);
    if (lane < n4) x4[lane] = {v.x * f, v.y * f, v.z * f, v.w * f};
}

__global__ void __launch_bounds__(kThreads) k_rms_rows_wave(RmsRows a) {
    const int row = (int)blockIdx.x * kWaveRowsPerBlk + (int)(threadIdx.x / kWave);
    if (row >= a.rows) return;
    const int lane = (int)(threadIdx.x % kWave), n4 = a.n >> 2;
    const float4* const x4 = reinterpret_cast<const float4*>(a.x + (int64_t)row * a.n);
    float4* const o4 = reinterpret_cast<float4*>(a.out + (int64_t)row * a.n);
    const float4* const w4 = a.w ? reinterpret_cast<const float4*>(a.w) : nullptr;
    float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
    float ss = 0.0f;
    if (lane < n4) {
        v = x4[lane];
        ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float f = rsqrtf(wave_sum_32(ss) / (float)a.n + a.eps);
    if (lane < n4) {
        const float4 w = w4 ? w4[lane] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        o4[lane] = {v.x * f * w.x, v.y * f * w.y, v.z * f * w.z, v.w * f * w.w};
    }
}

}  // namespace
}  // namespace tona::gpu::inkling
