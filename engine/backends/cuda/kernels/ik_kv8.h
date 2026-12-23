// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The quantized KV cache of the global visits of Inkling 2 Mini and the layers of Ministral 3 (models/kv_int8.h: per KV
// head K and V as 8-bit or packed 4-bit values, then one f32 scale per 32 values), device side: the store of one value
// by a warp (a group of 32 values per warp) and the loads of the attention kernels. Write and read use the shared
// rounding functions, so they cannot round apart.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "models/kv_int8.h"

namespace tona::cuda {

using tona::kv8::RowShape;

// Where a K or V vector of one head goes: the row of the position and the head
struct IkKv8Dst {
    uint8_t* row;
    int nkv, hd, kvh;
    bool is_v;
    tona::kv8::RowFormat fmt = tona::kv8::kInt8;
};

// Value x of dimension d of the vector dst into the row. All 32 lanes of the warp call it with the 32 values of one
// group (d a multiple of 32 in lane 0). A 4-bit value shares its byte with the neighbor lane: the even lane builds the
// whole byte from its own value and the shuffled one and writes it once, so no two lanes write one byte.
__device__ inline void ik_kv8_store(float x, const IkKv8Dst& dst, int d) {
    uint8_t* const r = dst.row;
    const int nkv = dst.nkv, hd = dst.hd, kvh = dst.kvh;
    const bool is_v = dst.is_v;
    const int bits = dst.fmt.bits(is_v);
    float m = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float sc = tona::kv8::scale_of(m, tona::kv8::levels_of(bits));
    const int q = tona::kv8::quantize(x, sc);
    const int q_next = bits == 4 ? __shfl_down_sync(0xffffffffu, q, 1) : 0;
    uint8_t* const vec = r + tona::kv8::vec_offset(hd, kvh, is_v, dst.fmt);
    if (bits == 8)
        reinterpret_cast<int8_t*>(vec)[d] = static_cast<int8_t>(q);
    else if ((d & 1) == 0)
        vec[d >> 1] = static_cast<uint8_t>((q & 0xf) | ((q_next & 0xf) << 4));
    if (d % tona::kv8::kGroup == 0)
        reinterpret_cast<float*>(r + tona::kv8::scale_offset(nkv, hd, kvh, is_v, dst.fmt))[d / tona::kv8::kGroup] = sc;
}

// Four dimensions d0 .. d0 + 3 of K or V (d0 a multiple of 4): the four values as int8 in one word (a 4-bit value is
// sign-extended) and the scale of their group
struct IkKv8x4 {
    uint32_t q;
    float scale;
};

__device__ inline IkKv8x4 ik_kv8_load4(const uint8_t* r, RowShape s, int kvh, bool is_v, int d0) {
    const uint8_t* vec = r + tona::kv8::vec_offset(s.hd, kvh, is_v, s.f);
    const float scale = reinterpret_cast<const float*>(
        r + tona::kv8::scale_offset(s.nkv, s.hd, kvh, is_v, s.f))[d0 / tona::kv8::kGroup];
    if (s.f.bits(is_v) == 8) return {*reinterpret_cast<const uint32_t*>(vec + d0), scale};
    const uint32_t w = *reinterpret_cast<const uint16_t*>(vec + d0 / 2);
    uint32_t q = 0;
#pragma unroll
    for (int i = 0; i < 4; i++)
        q |= (static_cast<uint32_t>((static_cast<int>(w << (28 - 4 * i))) >> 28) & 0xffu) << (8 * i);
    return {q, scale};
}

__device__ inline float4 ik_kv8_float4(const IkKv8x4& v) {
    const int8_t* q = reinterpret_cast<const int8_t*>(&v.q);
    return make_float4(tona::kv8::dequantize(q[0], v.scale), tona::kv8::dequantize(q[1], v.scale),
                       tona::kv8::dequantize(q[2], v.scale), tona::kv8::dequantize(q[3], v.scale));
}

}  // namespace tona::cuda
