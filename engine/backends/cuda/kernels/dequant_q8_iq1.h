// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// int8 unpackers of IQ2_XS (type 17) and IQ1_S (type 19), the Inkling expert formats beyond IQ2_XXS; the
// specializations of decode_sub_q8 (dequant_q8.h) that the matvec and dequantization dispatch of these two types
// instantiate.
#pragma once
#include "backends/cuda/kernels/dequant_q8.h"

namespace tona::cuda::kern {

template <bool Staged = false>
__device__ __forceinline__ void decode_iq2xs(const uint8_t* row, int sub, Dec32& o, const uint64_t* grid) {
    const uint8_t* b = row + (sub >> 3) * 74;
    const int ib = sub & 7;
    const uint32_t q0 = ld_u32_a2(b + 2 + 8 * ib), q1 = ld_u32_a2(b + 6 + 8 * ib);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t q = ((l < 2 ? q0 : q1) >> (16 * (l & 1))) & 0xFFFFu;
        const uint64_t g = ld_iq64<Staged>(grid, static_cast<int>(q & 511u));
        apply_sign7_pair(static_cast<uint32_t>(g), static_cast<uint32_t>(g >> 32), q >> 9, o.w[2 * l], o.w[2 * l + 1]);
    }
    const int sc = b[66 + ib];
    const float d = __fmul_rn(fp16_bits_to_f32(ld_u16(b)), 0.125f);
    o.s_lo = __fmul_rn(d, static_cast<float>(1 + 2 * (sc & 0xF)));
    o.s_hi = __fmul_rn(d, static_cast<float>(1 + 2 * (sc >> 4)));
}

template <>
__device__ __forceinline__ void decode_sub_q8<17>(const uint8_t* row, int sub, Dec32& o) {
    decode_iq2xs<false>(row, sub, o, c_iq2xs_grid.v);
}

// IQ1_S: signed ternary grid, s = d (1 + 2 scale), offset b = s delta with delta = +-0.125 from qh bit 15
template <>
__device__ __forceinline__ void decode_sub_q8<19>(const uint8_t* row, int sub, Dec32& o) {
    const uint8_t* b = row + (sub >> 3) * 50;
    const int ib = sub & 7;
    const uint32_t qs = ld_u32_a2(b + 2 + 4 * ib);
    const uint32_t qh = ld_u16(b + 34 + 2 * ib);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint64_t g = __ldg(&c_iq1s_grid.v[((qs >> (8 * l)) & 0xFFu) | (((qh >> (3 * l)) & 7u) << 8)]);
        o.w[2 * l] = static_cast<int32_t>(static_cast<uint32_t>(g));
        o.w[2 * l + 1] = static_cast<int32_t>(static_cast<uint32_t>(g >> 32));
    }
    const float s =
        __fmul_rn(fp16_bits_to_f32(ld_u16(b)), static_cast<float>(1 + 2 * static_cast<int>((qh >> 12) & 7u)));
    o.s_lo = o.s_hi = s;
    o.b_lo = o.b_hi = __fmul_rn(s, (qh & 0x8000u) ? -0.125f : 0.125f);
}

// IQ1_M (type 29): 56 bytes per 256 weights = 32B qs + 16B qh + 8B scales.
// Exact folding: dl * (grid +- 1/8) = (dl / 8) * (8 * grid +- 1) in signed int8 ({-9,-7,-1,+1,+7,+9}), zero offset.
__device__ __forceinline__ int32_t iq1m_scale8_add(uint32_t g32, bool neg) {
    const uint32_t s = (g32 << 3) & 0xF8F8F8F8u;
    return static_cast<int32_t>(__vadd4(s, neg ? 0xFFFFFFFFu : 0x01010101u));
}

template <>
__device__ __forceinline__ void decode_sub_q8<29>(const uint8_t* row, int sub, Dec32& o) {
    const uint8_t* b = row + (sub >> 3) * 56;
    const int ib = sub & 7;
    const uint32_t qs = ld_u32_a2(b + 4 * ib);
    const uint32_t qh = ld_u16(b + 32 + 2 * ib);
    const uint32_t s0 = ld_u16(b + 48), s1 = ld_u16(b + 50), s2 = ld_u16(b + 52), s3 = ld_u16(b + 54);
    const uint16_t d16 =
        static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
    const float d = __fmul_rn(fp16_bits_to_f32(d16), 0.125f);
    const uint32_t sc = ld_u16(b + 48 + 2 * (ib >> 1)) >> (6 * (ib & 1));
    o.s_lo = __fmul_rn(d, static_cast<float>(1 + 2 * static_cast<int>(sc & 7u)));
    o.s_hi = __fmul_rn(d, static_cast<float>(1 + 2 * static_cast<int>((sc >> 3) & 7u)));
    const uint32_t idx[4] = {(qs & 0xFFu) | ((qh << 8) & 0x700u), ((qs >> 8) & 0xFFu) | ((qh << 4) & 0x700u),
                             ((qs >> 16) & 0xFFu) | (qh & 0x700u), ((qs >> 24) & 0xFFu) | ((qh >> 4) & 0x700u)};
    const bool neg[4] = {(qh & 0x0008u) != 0, (qh & 0x0080u) != 0, (qh & 0x0800u) != 0, (qh & 0x8000u) != 0};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint64_t g = __ldg(&c_iq1s_grid.v[idx[l]]);
        o.w[2 * l] = iq1m_scale8_add(static_cast<uint32_t>(g), neg[l]);
        o.w[2 * l + 1] = iq1m_scale8_add(static_cast<uint32_t>(g >> 32), neg[l]);
    }
}

}  // namespace tona::cuda::kern
