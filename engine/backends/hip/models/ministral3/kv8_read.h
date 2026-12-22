// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Reads of the int8 KV cache of Ministral 3 (models/kv_int8.h: per KV head K and V as int8, then one f32 scale per 32
// values; one row per position and layer). The write is k_m3_kv8_write (kernels.hip) through kv8_store_wave. Device
// code.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "backends/hip/models/ministral3/kernels.h"
#include "models/kv_int8.h"

namespace tona::gpu::ministral3 {

using Kv8Half8 = _Float16 __attribute__((ext_vector_type(8)));

__device__ inline const uint8_t* kv8_row(const AttnArgs& a, int64_t p) {
    return a.kv8 + p * tona::kv8::row_bytes(a.nkv, a.hd);
}

__device__ inline float kv8_scale(const uint8_t* r, const AttnArgs& a, int kvh, bool is_v, int d) {
    return reinterpret_cast<const float*>(r + tona::kv8::scale_offset(a.nkv, a.hd, kvh, is_v))[d / tona::kv8::kGroup];
}

// Dimension d of K or V of one head
__device__ inline float kv8_load1(const uint8_t* r, const AttnArgs& a, int kvh, bool is_v, int d) {
    return tona::kv8::dequantize(reinterpret_cast<const int8_t*>(r + tona::kv8::vec_offset(a.hd, kvh, is_v))[d],
                                 kv8_scale(r, a, kvh, is_v, d));
}

// Dimensions d0 .. d0 + 7 (d0 a multiple of 8) as F16, the staging of the tile kernels: q * scale in f32, then rounded
__device__ inline Kv8Half8 kv8_load8_f16(const uint8_t* r, const AttnArgs& a, int kvh, bool is_v, int d0) {
    const float sc = kv8_scale(r, a, kvh, is_v, d0);
    const uint2 w = *reinterpret_cast<const uint2*>(r + tona::kv8::vec_offset(a.hd, kvh, is_v) + d0);
    const int8_t* q = reinterpret_cast<const int8_t*>(&w);
    Kv8Half8 out;
#pragma unroll
    for (int j = 0; j < 8; j++) out[j] = (_Float16)tona::kv8::dequantize(q[j], sc);
    return out;
}

// K (is_v false) or V of position p, head kvh, dimension d, from whichever cache the call has
__device__ inline float kv_value(const AttnArgs& a, bool is_v, int64_t p, int kvh, int d) {
    if (a.kv8) return kv8_load1(kv8_row(a, p), a, kvh, is_v, d);
    return (float)(is_v ? a.vc : a.kc)[(p * a.nkv + kvh) * a.hd + d];
}

}  // namespace tona::gpu::ministral3
