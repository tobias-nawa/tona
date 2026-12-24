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
#include <stdexcept>

#include "models/kv_int8.h"

namespace tona::cuda {

using tona::kv8::RowShape;

// A row format fixed at compile time. The kernels take it as a template argument, so the bit width of a load or store
// and the offsets inside a row are constants and no instruction decides the format per value.
template <int KB, int VB>
struct IkFmt {
    static constexpr int kb = KB, vb = VB;
};
template <class Fm>
__host__ __device__ constexpr tona::kv8::RowFormat ik_fmt() {
    return {Fm::kb, Fm::vb};
}
using IkFmtI8 = IkFmt<8, 8>;
using IkFmtI4 = IkFmt<4, 4>;
using IkFmtK8V4 = IkFmt<8, 4>;

// The instance a launcher picks: only the formats a model has. The cache of a call without quantized rows takes the 8
// bit instance (its kernels never read a row).
enum class IkKvKind { i8, i4, k8v4 };

inline IkKvKind ik_inkling_kv_kind(bool quantized, tona::kv8::RowFormat f) {
    if (!quantized || f == tona::kv8::kInt8) return IkKvKind::i8;
    if (f == tona::kv8::kInt4) return IkKvKind::i4;
    throw std::runtime_error("CUDA inkling2: unsupported KV row format");
}

inline IkKvKind ik_ministral_kv_kind(bool quantized, tona::kv8::RowFormat f) {
    if (!quantized || f == tona::kv8::kInt8) return IkKvKind::i8;
    if (f == tona::kv8::kK8V4) return IkKvKind::k8v4;
    throw std::runtime_error("CUDA mistral3: unsupported KV row format");
}

// Where a K or V vector of one head goes: the row of the position and the head
struct IkKv8Dst {
    uint8_t* row;
    int nkv, hd, kvh;
    bool is_v;
};

// Value x of dimension d of the vector dst into the row. All 32 lanes of the warp call it with the 32 values of one
// group (d a multiple of 32 in lane 0). A 4-bit value shares its byte with the neighbor lane: the even lane builds the
// whole byte from its own value and the shuffled one and writes it once, so no two lanes write one byte.
template <class Fm>
__device__ inline void ik_kv8_store(float x, const IkKv8Dst& dst, int d) {
    constexpr tona::kv8::RowFormat fmt = ik_fmt<Fm>();
    uint8_t* const r = dst.row;
    const int nkv = dst.nkv, hd = dst.hd, kvh = dst.kvh;
    const bool is_v = dst.is_v;
    const int bits = fmt.bits(is_v);
    float m = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float sc = tona::kv8::scale_of(m, tona::kv8::levels_of(bits));
    const int q = tona::kv8::quantize(x, sc);
    const int q_next = bits == 4 ? __shfl_down_sync(0xffffffffu, q, 1) : 0;
    uint8_t* const vec = r + tona::kv8::vec_offset(hd, kvh, is_v, fmt);
    if (bits == 8)
        reinterpret_cast<int8_t*>(vec)[d] = static_cast<int8_t>(q);
    else if ((d & 1) == 0)
        vec[d >> 1] = tona::kv8::pack_pair(q, q_next);
    if (d % tona::kv8::kGroup == 0)
        reinterpret_cast<float*>(r + tona::kv8::scale_offset(nkv, hd, kvh, is_v, fmt))[d / tona::kv8::kGroup] = sc;
}

// Four dimensions d0 .. d0 + 3 of K or V (d0 a multiple of 4): the four values as int8 in one word (a 4-bit value is
// sign-extended) and the scale of their group
struct IkKv8x4 {
    uint32_t q;
    float scale;
};

// Four packed 4-bit values (16 bits, even index lowest) as four sign-extended int8 in one word, value 0 lowest; the
// same word as tona::kv8::unpack4_i8x4, in about 9 integer instructions instead of one shift pair and one pack per
// value: the even nibbles and the odd nibbles go to the low half of byte lanes (and, shift, and), a lane whose bit 3 is
// set gets 0xF0 added (x + (x & 0x08080808) * 30; the two terms share no bit and no lane overflows, 8 * 30 = 240), and
// __byte_perm (PTX prmt.b32: result byte i = byte (s >> 4i & 7) of the 8 bytes y:x) interleaves the two. Relies on the
// CUDA Math API description of __byte_perm (only the low 3 bits of a selector nibble count) and on two's complement
// nibbles. All 65536 words were compared with the shared function on the host; test_cuda_ik_attn, test_cuda_ik_tile and
// test_cuda_ministral3_kv8 cover the 4-bit rows on the card.
__device__ inline uint32_t ik_unpack4_i8x4(uint32_t w16) {
    const uint32_t ev = w16 & 0x0f0fu, od = (w16 >> 4) & 0x0f0fu;
    const uint32_t se = ev + (ev & 0x0808u) * 30u, so = od + (od & 0x0808u) * 30u;
    return __byte_perm(se, so, 0x5140);
}

template <class Fm>
__device__ inline IkKv8x4 ik_kv8_load4(const uint8_t* r, RowShape s, int kvh, bool is_v, int d0) {
    constexpr tona::kv8::RowFormat fmt = ik_fmt<Fm>();
    const uint8_t* vec = r + tona::kv8::vec_offset(s.hd, kvh, is_v, fmt);
    const float scale = reinterpret_cast<const float*>(
        r + tona::kv8::scale_offset(s.nkv, s.hd, kvh, is_v, fmt))[d0 / tona::kv8::kGroup];
    if (fmt.bits(is_v) == 8) return {*reinterpret_cast<const uint32_t*>(vec + d0), scale};
    const uint32_t w = *reinterpret_cast<const uint16_t*>(vec + d0 / 2);
    return {ik_unpack4_i8x4(w), scale};
}

__device__ inline float4 ik_kv8_float4(const IkKv8x4& v) {
    const int8_t* q = reinterpret_cast<const int8_t*>(&v.q);
    return make_float4(tona::kv8::dequantize(q[0], v.scale), tona::kv8::dequantize(q[1], v.scale),
                       tona::kv8::dequantize(q[2], v.scale), tona::kv8::dequantize(q[3], v.scale));
}

}  // namespace tona::cuda
