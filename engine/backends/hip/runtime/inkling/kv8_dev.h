// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Reads of the quantized KV cache of the global visits (models/kv_int8.h) for the attention kernels of Inkling: the
// argument struct supplies the shape and the format, backends/hip/kernels/kv8_load.h does the unpacking. The write is
// in kv8_write.hip; both use the same rounding functions. Device code.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "backends/hip/kernels/kv8_load.h"
#include "backends/hip/runtime/inkling/kernels.h"

namespace tona::gpu::inkling {

using tona::gpu::Kv8Half8;

__device__ inline RowShape kv8_shape(const AttendRel& a) { return {a.nkv, a.hd, a.kv8_fmt}; }

// The row of cell p in the cache of one global visit (the cache has no ring)
__device__ inline const uint8_t* kv8_row(const AttendRel& a, int64_t p) {
    return tona::gpu::kv8_row_at(a.kv8, p, kv8_shape(a));
}

// Dimensions d0 .. d0 + 3 (d0 a multiple of 4) of K or V of one head
__device__ inline float4 kv8_load4(const uint8_t* r, const AttendRel& a, int kvh, bool is_v, int d0) {
    return tona::gpu::kv8_at4(r, kv8_shape(a), kvh, is_v, d0);
}

// Dimension d of K or V of one head
__device__ inline float kv8_load1(const uint8_t* r, const AttendRel& a, int kvh, bool is_v, int d) {
    return tona::gpu::kv8_at(r, kv8_shape(a), kvh, is_v, d);
}

// Dimensions d0 .. d0 + 7 (d0 a multiple of 8) as f16, the staging of the WMMA kernels
__device__ inline Kv8Half8 kv8_load8_f16(const uint8_t* r, const AttendRel& a, int kvh, bool is_v, int d0) {
    return tona::gpu::kv8_at8_f16(r, kv8_shape(a), kvh, is_v, d0);
}

// The same reads with the format as a template argument (see dispatch_row_format): the hot decode and verify kernels
template <tona::kv8::RowFormat F>
__device__ inline RowShape kv8_shape_f(const AttendRel& a) {
    return {a.nkv, a.hd, F};
}
template <tona::kv8::RowFormat F>
__device__ inline const uint8_t* kv8_row_f(const AttendRel& a, int64_t p) {
    return tona::gpu::kv8_row_at(a.kv8, p, kv8_shape_f<F>(a));
}
template <tona::kv8::RowFormat F>
__device__ inline float4 kv8_load4_f(const uint8_t* r, const AttendRel& a, int kvh, bool is_v, int d0) {
    return tona::gpu::kv8_at4(r, kv8_shape_f<F>(a), kvh, is_v, d0);
}
template <tona::kv8::RowFormat F>
__device__ inline float kv8_load1_f(const uint8_t* r, const AttendRel& a, int kvh, bool is_v, int d) {
    return tona::gpu::kv8_at(r, kv8_shape_f<F>(a), kvh, is_v, d);
}
template <tona::kv8::RowFormat F>
__device__ inline Kv8Half8 kv8_load8_f16_f(const uint8_t* r, const AttendRel& a, int kvh, bool is_v, int d0) {
    return tona::gpu::kv8_at8_f16(r, kv8_shape_f<F>(a), kvh, is_v, d0);
}

}  // namespace tona::gpu::inkling
