// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The wave-level store of one value into the int8 KV row (models/kv_int8.h), shared by every model's write kernel (and
// the fused decode kernel of Inkling) so that all round the same way. Device code, wave32.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "models/kv_int8.h"
#include "models/kv_probe.h"

namespace tona::gpu {

// The level counts of the writes of one layer: 127 as shipped. The 4-bit probe (models/kv_probe.h) lowers them, for all
// rows or, with `low`, for the positions the table marks.
struct Kv8Levels {
    int k = tona::kv8::kLevels, v = tona::kv8::kLevels;
    int low_k = tona::kv8::kLevels, low_v = tona::kv8::kLevels;
    const uint8_t* low = nullptr;
    int rot = 0;  // 32: rows written with fewer than 127 levels go through the Hadamard round trip (models/kv_probe.h)
    __host__ __device__ int at(bool is_v, int64_t pos) const {
        return low && low[pos] ? (is_v ? low_v : low_k) : (is_v ? v : k);
    }
};

// Where a K or V vector of one head goes: the row of the position and the head
struct Kv8Dst {
    uint8_t* row;
    int nkv, hd, kvh;
    bool is_v;
    int levels = tona::kv8::kLevels;              // 127 as shipped; 7 for the 4-bit probe (models/kv_probe.h)
    int rot = 0;                                  // the probe's rotation of the group (Kv8Levels::rot)
    tona::kv8::RowFormat fmt = tona::kv8::kInt8;  // bits of K and V in the row
};

// Orthonormal Hadamard transform of the 32 values of the wave (one per lane); it is its own inverse
__device__ inline float kv8_wave_hadamard32(float v) {
    const int lane = threadIdx.x & 31;
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor(v, s, 32);
        v = (lane & s) ? o - v : v + o;
    }
    return v * 0.17677669529663687f;  // 1 / sqrt(32)
}

// What the probe's cache holds for x with a rotation: H x rounded to `levels` per group, then back through H
__device__ inline float kv8_probe_rotate_round(float x, int levels) {
    const float y = kv8_wave_hadamard32(x);
    float m = fabsf(y);
    for (int off = 16; off > 0; off /= 2) m = fmaxf(m, __shfl_xor(m, off, 32));
    const float sc = tona::kv8::probe_scale(m, levels);
    return kv8_wave_hadamard32(tona::kv8::dequantize(tona::kv8::quantize(y, sc), sc));
}

// Value x of dimension d of the vector dst into the row. All 32 lanes of the wave call it, with the 32 values of one
// group (d a multiple of 32 in lane 0); `live` false: the lane takes part in the maximum with 0 and stores nothing.
__device__ inline void kv8_store_wave(float x, const Kv8Dst& dst, int d, bool live) {
    uint8_t* const r = dst.row;
    const int nkv = dst.nkv, hd = dst.hd, kvh = dst.kvh;
    const bool is_v = dst.is_v;
    int levels = dst.levels;
    if (dst.rot && levels != tona::kv8::kLevels) {  // the probe's rotated arm: the rounded values go in as int8 again
        x = kv8_probe_rotate_round(x, levels);
        levels = tona::kv8::kLevels;
    }
    const int bits = dst.fmt.bits(is_v);
    if (bits == 4) levels = tona::kv8::kLevels4;
    float m = fabsf(x);
    for (int off = 16; off > 0; off /= 2) m = fmaxf(m, __shfl_xor(m, off, 32));
    const float sc = tona::kv8::probe_scale(m, levels);
    const int q = tona::kv8::quantize(x, sc);
    const int q_next = bits == 4 ? __shfl_down(q, 1, 32) : 0;  // every lane takes part; the even lane builds the byte
    if (!live) return;
    uint8_t* const vec = r + tona::kv8::vec_offset(hd, kvh, is_v, dst.fmt);
    if (bits == 8)
        reinterpret_cast<int8_t*>(vec)[d] = (int8_t)q;
    else if ((d & 1) == 0)
        vec[d >> 1] = (uint8_t)((q & 0xf) | ((q_next & 0xf) << 4));  // the whole byte, written once
    if (d % tona::kv8::kGroup == 0)
        reinterpret_cast<float*>(r + tona::kv8::scale_offset(nkv, hd, kvh, is_v, dst.fmt))[d / tona::kv8::kGroup] = sc;
}

}  // namespace tona::gpu
