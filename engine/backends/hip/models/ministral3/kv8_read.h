// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Reads of the quantized KV cache of Ministral 3 (models/kv_int8.h; one row per position and layer): the argument
// struct supplies the shape and the format, backends/hip/kernels/kv8_load.h does the unpacking. The write is
// k_m3_kv8_write (kernels.hip) through kv8_store_wave. Device code.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "backends/hip/kernels/kv8_load.h"
#include "backends/hip/models/ministral3/kernels.h"

namespace tona::gpu::ministral3 {

using tona::gpu::Kv8Half8;

__device__ inline RowShape kv8_shape(const AttnArgs& a) { return {a.nkv, a.hd, a.kv8_fmt}; }

__device__ inline const uint8_t* kv8_row(const AttnArgs& a, int64_t p) {
    return tona::gpu::kv8_row_at(a.kv8, p, kv8_shape(a));
}

// Dimension d of K or V of one head
__device__ inline float kv8_load1(const uint8_t* r, const AttnArgs& a, int kvh, bool is_v, int d) {
    return tona::gpu::kv8_at(r, kv8_shape(a), kvh, is_v, d);
}

// Dimensions d0 .. d0 + 7 (d0 a multiple of 8) as F16, the staging of the tile kernels
__device__ inline Kv8Half8 kv8_load8_f16(const uint8_t* r, const AttnArgs& a, int kvh, bool is_v, int d0) {
    return tona::gpu::kv8_at8_f16(r, kv8_shape(a), kvh, is_v, d0);
}

// K (is_v false) or V of position p, head kvh, dimension d, from whichever cache the call has
__device__ inline float kv_value(const AttnArgs& a, bool is_v, int64_t p, int kvh, int d) {
    if (a.kv8) return kv8_load1(kv8_row(a, p), a, kvh, is_v, d);
    return (float)(is_v ? a.vc : a.kc)[(p * a.nkv + kvh) * a.hd + d];
}

}  // namespace tona::gpu::ministral3
