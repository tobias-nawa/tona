// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The int8 KV cache of the global visits of Inkling 2 Mini (models/kv_int8.h: per KV head K and V as int8, then one f32
// scale per 32 values), device side: the store of one value by a warp (a group of 32 values per warp) and the loads
// of the attention kernels. Write and read use the shared rounding functions, so they cannot round apart.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "models/kv_int8.h"

namespace tona::cuda {

// Where a K or V vector of one head goes: the row of the position and the head
struct IkKv8Dst {
    uint8_t* row;
    int nkv, hd, kvh;
    bool is_v;
};

// Value x of dimension d of the vector dst into the row. All 32 lanes of the warp call it with the 32 values of one
// group (d a multiple of 32 in lane 0)
__device__ inline void ik_kv8_store(float x, const IkKv8Dst& dst, int d) {
    uint8_t* const r = dst.row;
    const int nkv = dst.nkv, hd = dst.hd, kvh = dst.kvh;
    const bool is_v = dst.is_v;
    float m = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float sc = tona::kv8::scale_of(m);
    reinterpret_cast<int8_t*>(r + tona::kv8::vec_offset(hd, kvh, is_v))[d] = tona::kv8::quantize(x, sc);
    if (d % tona::kv8::kGroup == 0)
        reinterpret_cast<float*>(r + tona::kv8::scale_offset(nkv, hd, kvh, is_v))[d / tona::kv8::kGroup] = sc;
}

// Four dimensions d0 .. d0 + 3 of K or V (d0 a multiple of 4): the packed int8 and the scale of their group
struct IkKv8x4 {
    uint32_t q;
    float scale;
};

__device__ inline IkKv8x4 ik_kv8_load4(const uint8_t* r, int nkv, int hd, int kvh, bool is_v, int d0) {
    return {*reinterpret_cast<const uint32_t*>(r + tona::kv8::vec_offset(hd, kvh, is_v) + d0),
            reinterpret_cast<const float*>(r + tona::kv8::scale_offset(nkv, hd, kvh, is_v))[d0 / tona::kv8::kGroup]};
}

__device__ inline float4 ik_kv8_float4(const IkKv8x4& v) {
    const int8_t* q = reinterpret_cast<const int8_t*>(&v.q);
    return make_float4(tona::kv8::dequantize(q[0], v.scale), tona::kv8::dequantize(q[1], v.scale),
                       tona::kv8::dequantize(q[2], v.scale), tona::kv8::dequantize(q[3], v.scale));
}

}  // namespace tona::cuda
