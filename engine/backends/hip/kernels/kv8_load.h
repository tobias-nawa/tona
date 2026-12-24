// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Reads of the quantized KV row (models/kv_int8.h) for the attention kernels of every model: the unpacking of 8-bit and
// 4-bit values sits here, next to the read, so the kernels stay as they were and only call these functions. A 4-bit
// vector holds two values per byte (even index in the low nibble, two's complement); the sign extension is a bit-field
// extract (v_bfe_i32 on RDNA4, one instruction per value). The format is a kernel argument and uniform over the wave,
// so the branch costs no divergence. Device code.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "models/kv_int8.h"

namespace tona::gpu {

using Kv8Half8 = _Float16 __attribute__((ext_vector_type(8)));

using tona::kv8::RowShape;

__device__ inline const uint8_t* kv8_row_at(const uint8_t* base, int64_t p, RowShape s) {
    return base + p * tona::kv8::row_bytes(s.nkv, s.hd, s.f);
}

__device__ inline float kv8_scale_at(const uint8_t* r, RowShape s, int kvh, bool is_v, int d) {
    return reinterpret_cast<const float*>(r +
                                          tona::kv8::scale_offset(s.nkv, s.hd, kvh, is_v, s.f))[d / tona::kv8::kGroup];
}

// The signed 4-bit value i (0..7) of the 32-bit word w
__device__ inline int kv8_nibble(uint32_t w, int i) { return tona::kv8::nibble_of(w, i); }

// Dimension d of K or V of one head
__device__ inline float kv8_at(const uint8_t* r, RowShape s, int kvh, bool is_v, int d) {
    const uint8_t* vec = r + tona::kv8::vec_offset(s.hd, kvh, is_v, s.f);
    return tona::kv8::dequantize(tona::kv8::load_q(vec, s.f.bits(is_v), d), kv8_scale_at(r, s, kvh, is_v, d));
}

// Dimensions d0 .. d0 + 3 (d0 a multiple of 4)
__device__ inline float4 kv8_at4(const uint8_t* r, RowShape s, int kvh, bool is_v, int d0) {
    const float sc = kv8_scale_at(r, s, kvh, is_v, d0);
    const uint8_t* vec = r + tona::kv8::vec_offset(s.hd, kvh, is_v, s.f);
    if (s.f.bits(is_v) == 4) {
        const uint32_t w = *reinterpret_cast<const uint16_t*>(vec + d0 / 2);
        return make_float4(
            tona::kv8::dequantize((int8_t)kv8_nibble(w, 0), sc), tona::kv8::dequantize((int8_t)kv8_nibble(w, 1), sc),
            tona::kv8::dequantize((int8_t)kv8_nibble(w, 2), sc), tona::kv8::dequantize((int8_t)kv8_nibble(w, 3), sc));
    }
    const uint32_t w = *reinterpret_cast<const uint32_t*>(vec + d0);
    const int8_t* q = reinterpret_cast<const int8_t*>(&w);
    return make_float4(tona::kv8::dequantize(q[0], sc), tona::kv8::dequantize(q[1], sc),
                       tona::kv8::dequantize(q[2], sc), tona::kv8::dequantize(q[3], sc));
}

// Dimensions d0 .. d0 + 7 (d0 a multiple of 8) as F16, the staging of the tile kernels: q * scale in f32, then rounded
__device__ inline Kv8Half8 kv8_at8_f16(const uint8_t* r, RowShape s, int kvh, bool is_v, int d0) {
    const float sc = kv8_scale_at(r, s, kvh, is_v, d0);
    const uint8_t* vec = r + tona::kv8::vec_offset(s.hd, kvh, is_v, s.f);
    Kv8Half8 out;
    if (s.f.bits(is_v) == 4) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(vec + d0 / 2);
#pragma unroll
        for (int j = 0; j < 8; j++) out[j] = (_Float16)tona::kv8::dequantize((int8_t)kv8_nibble(w, j), sc);
        return out;
    }
    const uint2 w = *reinterpret_cast<const uint2*>(vec + d0);
    const int8_t* q = reinterpret_cast<const int8_t*>(&w);
#pragma unroll
    for (int j = 0; j < 8; j++) out[j] = (_Float16)tona::kv8::dequantize(q[j], sc);
    return out;
}

// Calls fn with the row format as a std::integral_constant, so that a kernel takes it as a template argument and the
// row offsets and the 4-bit branches fold at compile time. Only the formats a model can have (StateFormat) exist.
template <class Fn>
inline void dispatch_row_format(tona::kv8::RowFormat f, Fn&& fn) {
    using tona::kv8::RowFormat;
    if (f == tona::kv8::kInt8)
        fn(std::integral_constant<RowFormat, tona::kv8::kInt8>{});
    else if (f == tona::kv8::kInt4)
        fn(std::integral_constant<RowFormat, tona::kv8::kInt4>{});
    else if (f == tona::kv8::kK8V4)
        fn(std::integral_constant<RowFormat, tona::kv8::kK8V4>{});
    else
        throw std::logic_error("the attention kernels have no instance for this KV row format");
}

}  // namespace tona::gpu
