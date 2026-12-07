// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Direct __constant__/L1-cache IQ grid decoder for RDNA4 TT=128 k_gemm_q2_swiz on IQ3_XXS/IQ3_S/IQ1_M: avoids the
// 2-4 KB LDS lookup table so sa + sb stays at 32 KB (2 WG/CU instead of 1 WG/CU). Bit-identical to decode_q8<TY>.
// IQ2_XXS (16) and IQ2_XS (17) keep LDS tables (L1-const regressed Bolt -5.5% / neutral on Kolibri). Included by
// gemm_q_dev.h.
#pragma once

#include "backends/hip/kernels/matvec/matvec_dev.h"

namespace tona::gpu {
namespace {

template <uint32_t TY>
__device__ __forceinline__ void decode_row_l1(const uint8_t* row, int in, int sub, const Tabs& tb, Dec& o) {
    if constexpr (TY == 29) {
        const uint8_t* b = row + (sub / 8) * 56;
        const int ib = sub % 8;
        const uint32_t qs = (uint32_t)ld4_a2(b + 4 * ib);
        const uint32_t qh = u16(b + 32 + 2 * ib);
        const uint32_t s0 = u16(b + 48), s1 = u16(b + 50), s2 = u16(b + 52), s3 = u16(b + 54);
        const uint16_t d16 = (uint16_t)((s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u));
        const float d = h2f(reinterpret_cast<const uint8_t*>(&d16)) * 0.125f;
        const uint32_t sc = u16(b + 48 + 2 * (ib >> 1)) >> (6 * (ib & 1));
        o.s_lo = d * (float)(1 + 2 * (int)(sc & 7u));
        o.s_hi = d * (float)(1 + 2 * (int)((sc >> 3) & 7u));
        const uint32_t idx[4] = {(qs & 0xffu) | ((qh << 8) & 0x700u), ((qs >> 8) & 0xffu) | ((qh << 4) & 0x700u),
                                 ((qs >> 16) & 0xffu) | (qh & 0x700u), ((qs >> 24) & 0xffu) | ((qh >> 4) & 0x700u)};
        const bool neg[4] = {(qh & 0x0008u) != 0, (qh & 0x0080u) != 0, (qh & 0x0800u) != 0, (qh & 0x8000u) != 0};
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t p = d_iq1s_pack.v[idx[l]];
            o.w[2 * l] = iq1m_unpack4(p & 0xffu, neg[l]);
            o.w[2 * l + 1] = iq1m_unpack4(p >> 8, neg[l]);
        }
    } else {
        decode_row<TY>(row, in, sub, tb, o);
    }
}

template <uint32_t TY>
constexpr bool q2_l1_capable() {
    return TY == 18 || TY == 21 || TY == 29;
}

}  // namespace
}  // namespace tona::gpu
