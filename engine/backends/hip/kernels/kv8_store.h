// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The wave-level store of one value into the int8 KV row (models/kv_int8.h), shared by every model's write kernel (and
// the fused decode kernel of Inkling) so that all round the same way. Device code, wave32.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "models/kv_int8.h"

namespace tona::gpu {

// Where a K or V vector of one head goes: the row of the position and the head
struct Kv8Dst {
    uint8_t* row;
    int nkv, hd, kvh;
    bool is_v;
};

// Value x of dimension d of the vector dst into the row. All 32 lanes of the wave call it, with the 32 values of one
// group (d a multiple of 32 in lane 0); `live` false: the lane takes part in the maximum with 0 and stores nothing.
__device__ inline void kv8_store_wave(float x, const Kv8Dst& dst, int d, bool live) {
    uint8_t* const r = dst.row;
    const int nkv = dst.nkv, hd = dst.hd, kvh = dst.kvh;
    const bool is_v = dst.is_v;
    float m = fabsf(x);
    for (int off = 16; off > 0; off /= 2) m = fmaxf(m, __shfl_xor(m, off, 32));
    const float sc = tona::kv8::scale_of(m);
    if (!live) return;
    reinterpret_cast<int8_t*>(r + tona::kv8::vec_offset(hd, kvh, is_v))[d] = tona::kv8::quantize(x, sc);
    if (d % tona::kv8::kGroup == 0)
        reinterpret_cast<float*>(r + tona::kv8::scale_offset(nkv, hd, kvh, is_v))[d / tona::kv8::kGroup] = sc;
}

}  // namespace tona::gpu
