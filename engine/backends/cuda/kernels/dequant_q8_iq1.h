// int8 unpackers of IQ2_XS (type 17) and IQ1_S (type 19), the Inkling expert formats beyond IQ2_XXS; the
// specializations of decode_sub_q8 (dequant_q8.h) that the matvec and dequantization dispatch of these two types
// instantiate.
#pragma once
#include "backends/cuda/kernels/dequant_q8.h"

namespace tona::cuda::kern {

template <>
__device__ __forceinline__ void decode_sub_q8<17>(const uint8_t* row, int sub, Dec32& o) {
    const uint8_t* b = row + (sub >> 3) * 74;
    const int ib = sub & 7;
    const uint32_t q0 = ld_u32_a2(b + 2 + 8 * ib), q1 = ld_u32_a2(b + 6 + 8 * ib);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t q = ((l < 2 ? q0 : q1) >> (16 * (l & 1))) & 0xFFFFu;
        const uint64_t g = __ldg(&c_iq2xs_grid.v[q & 511u]);
        const uint64_t mk = __ldg(&c_kmask3.v[q >> 9]);
        o.w[2 * l] = apply_sign_mask(static_cast<uint32_t>(g), static_cast<uint32_t>(mk));
        o.w[2 * l + 1] = apply_sign_mask(static_cast<uint32_t>(g >> 32), static_cast<uint32_t>(mk >> 32));
    }
    const int sc = b[66 + ib];
    const float d = __fmul_rn(fp16_bits_to_f32(ld_u16(b)), 0.125f);
    o.s_lo = __fmul_rn(d, static_cast<float>(1 + 2 * (sc & 0xF)));
    o.s_hi = __fmul_rn(d, static_cast<float>(1 + 2 * (sc >> 4)));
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

}  // namespace tona::cuda::kern
