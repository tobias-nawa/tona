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
    tona::kv8::RowFormat fmt = tona::kv8::kInt8;  // bits of K and V in the row
};

// Value x of dimension d of the vector dst into the row. All 32 lanes of the wave call it, with the 32 values of one
// group (d a multiple of 32 in lane 0); `live` false: the lane takes part in the maximum with 0 and stores nothing.
__device__ inline void kv8_store_wave(float x, const Kv8Dst& dst, int d, bool live) {
    uint8_t* const r = dst.row;
    const int nkv = dst.nkv, hd = dst.hd, kvh = dst.kvh;
    const bool is_v = dst.is_v;
    const int bits = dst.fmt.bits(is_v);
    const int levels = tona::kv8::levels_of(bits);
    float m = fabsf(x);
    for (int off = 16; off > 0; off /= 2) m = fmaxf(m, __shfl_xor(m, off, 32));
    const float sc = tona::kv8::scale_of(m, levels);
    const int q = (int)tona::kv8::quantize(x, sc);
    const int q_next = bits == 4 ? __shfl_down(q, 1, 32) : 0;  // every lane takes part; the even lane builds the byte
    if (!live) return;
    uint8_t* const vec = r + tona::kv8::vec_offset(hd, kvh, is_v, dst.fmt);
    if (bits == 8)
        reinterpret_cast<int8_t*>(vec)[d] = (int8_t)q;
    else if ((d & 1) == 0)
        vec[d >> 1] = tona::kv8::pack_pair(q, q_next);  // the whole byte, written once
    if (d % tona::kv8::kGroup == 0)
        reinterpret_cast<float*>(r + tona::kv8::scale_offset(nkv, hd, kvh, is_v, dst.fmt))[d / tona::kv8::kGroup] = sc;
}

}  // namespace tona::gpu
