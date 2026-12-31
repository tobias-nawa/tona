// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Task of the matvec chain as the device sees it (DevTask), the per-pass state (Batch) and the small helpers that
// resolve a unit of a task. Part of matvec_dev.h; do not include on its own.
#pragma once

#include "backends/hip/kernels/matvec/matvec_host.h"
#include "backends/hip/kernels/matvec/matvec_q8_core.h"
#include "backends/hip/kernels/matvec/matvec_tables.h"

namespace tona::gpu {
namespace {

#ifndef CHAIN_WAVES
#define CHAIN_WAVES 16
#endif

// Resolve the pointers of unit u of the task (expert group); returns the unit within the matrix and in mask the
// vectors that need it
__device__ __forceinline__ int64_t resolve_unit(DevTask& t, int64_t u, const Batch& bt, uint32_t& mask) {
    mask = ~0u;
    if (t.n_exp <= 1) return u;
    const int32_t* slots = bt.slots;
    const int e = (int)((uint32_t)u / (uint32_t)t.upe);
    if (bt.masks) mask = bt.masks[t.slot_e + e];
    t.w += (int64_t)slots[t.slot_e + e] * t.slot_stride;
    t.x += e * t.x_e;
    if (t.xq) t.xq += e * t.x_e, t.xm += e * t.x_e / 32;
    t.y += e * t.y_e;
    return u - (int64_t)e * t.upe;
}

__device__ __forceinline__ float epilogue(const DevTask& t, float s) {
    if (t.act_scale != 0.0f) {
        const float v = s * t.act_scale;
        return v / (1.0f + __expf(-v));
    }
    return s;
}

// All grid tables once per block into LDS (14 KB), for the int8 tasks of the chain
#define TABS_DECL                                                                                     \
    __shared__ __attribute__((aligned(16))) uint64_t lds_iq2s[1024], lds_m8[256], lds_m3[128];        \
    __shared__ __attribute__((aligned(16))) uint32_t lds_iq3xxs[256], lds_iq3s[512];                  \
    {                                                                                                 \
        auto cp = [](auto* dst, const auto* src, int n) {                                             \
            const uint4* s4 = reinterpret_cast<const uint4*>(src);                                    \
            uint4* d4 = reinterpret_cast<uint4*>(dst);                                                \
            for (int i = threadIdx.x; i < n * (int)sizeof(*src) / 16; i += blockDim.x) d4[i] = s4[i]; \
        };                                                                                            \
        cp(lds_iq2s, d_iq2s_grid, 1024), cp(lds_m8, d_kmask8, 256), cp(lds_m3, d_kmask3, 128);        \
        cp(lds_iq3xxs, d_iq3xxs_grid, 256), cp(lds_iq3s, d_iq3s_grid, 512);                           \
        __syncthreads();                                                                              \
    }                                                                                                 \
    const Tabs tabs { lds_iq2s, lds_iq3xxs, lds_iq3s, lds_m8, lds_m3 }

}  // namespace
}  // namespace tona::gpu
