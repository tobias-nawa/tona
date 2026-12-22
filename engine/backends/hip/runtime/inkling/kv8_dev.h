// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Reads of the int8 KV cache of the global visits (models/kv_int8.h: per KV head K and V as int8, then one f32 scale
// per 32 values) for the attention kernels. The write is in kv8_write.hip; both round with the same functions. Device
// code.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "backends/hip/runtime/inkling/kernels.h"
#include "models/kv_int8.h"

namespace tona::gpu::inkling {

using Kv8Half8 = _Float16 __attribute__((ext_vector_type(8)));

// The row of cell p in the cache of one global visit (the cache has no ring)
__device__ inline const uint8_t* kv8_row(const AttendRel& a, int64_t p) {
    return a.kv8 + p * tona::kv8::row_bytes(a.nkv, a.hd);
}

__device__ inline float kv8_scale(const uint8_t* r, const AttendRel& a, int kvh, bool is_v, int d) {
    return reinterpret_cast<const float*>(r + tona::kv8::scale_offset(a.nkv, a.hd, kvh, is_v))[d / tona::kv8::kGroup];
}

// Dimensions d0 .. d0 + 3 (d0 a multiple of 4) of K or V of one head
__device__ inline float4 kv8_load4(const uint8_t* r, const AttendRel& a, int kvh, bool is_v, int d0) {
    const float sc = kv8_scale(r, a, kvh, is_v, d0);
    const uint32_t w = *reinterpret_cast<const uint32_t*>(r + tona::kv8::vec_offset(a.hd, kvh, is_v) + d0);
    const int8_t* q = reinterpret_cast<const int8_t*>(&w);
    return make_float4(tona::kv8::dequantize(q[0], sc), tona::kv8::dequantize(q[1], sc),
                       tona::kv8::dequantize(q[2], sc), tona::kv8::dequantize(q[3], sc));
}

// Dimension d of K or V of one head
__device__ inline float kv8_load1(const uint8_t* r, const AttendRel& a, int kvh, bool is_v, int d) {
    return tona::kv8::dequantize(reinterpret_cast<const int8_t*>(r + tona::kv8::vec_offset(a.hd, kvh, is_v))[d],
                                 kv8_scale(r, a, kvh, is_v, d));
}

// Dimensions d0 .. d0 + 7 (d0 a multiple of 8) as f16, the staging of the WMMA kernels: q * scale in f32, then rounded
__device__ inline Kv8Half8 kv8_load8_f16(const uint8_t* r, const AttendRel& a, int kvh, bool is_v, int d0) {
    const float sc = kv8_scale(r, a, kvh, is_v, d0);
    const uint2 w = *reinterpret_cast<const uint2*>(r + tona::kv8::vec_offset(a.hd, kvh, is_v) + d0);
    const int8_t* q = reinterpret_cast<const int8_t*>(&w);
    Kv8Half8 out;
#pragma unroll
    for (int j = 0; j < 8; j++) out[j] = (_Float16)tona::kv8::dequantize(q[j], sc);
    return out;
}

}  // namespace tona::gpu::inkling
