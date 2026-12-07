// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// int8 path: unpacking of IQ2_XS, IQ1_S, and IQ1_M into a Dec, with 4 KB LDS-resident lookup tables (2-bit-packed
// ternary grid shrinks d_iq1s_grid from 16 KB to 4 KB so both fit alongside k_mega and 2-WG/CU gemm_q2_swiz).
// Part of matvec_dev.h; do not include on its own.
#pragma once

#include "backends/hip/kernels/matvec/matvec_q8_core.h"
#include "gguf/quant_tables_iq1s.h"
#include "gguf/quant_tables_iq2xs.h"

namespace tona::gpu {
namespace {

struct Iq2xsGrid {
    uint64_t v[512];
};
constexpr Iq2xsGrid make_iq2xs_grid() noexcept {
    Iq2xsGrid g{};
    for (int i = 0; i < 512; i++) g.v[i] = tona::tables::iq2xs_grid[i];
    return g;
}
__constant__ constinit Iq2xsGrid d_iq2xs_grid = make_iq2xs_grid();
__shared__ __attribute__((aligned(16))) uint64_t lds_iq2xs[512];
__device__ __forceinline__ void load_iq2xs_lds() {
    const uint4* const s = reinterpret_cast<const uint4*>(d_iq2xs_grid.v);
    uint4* const d = reinterpret_cast<uint4*>(lds_iq2xs);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) d[i] = s[i];
}

// 2-bit-packed ternary grid (4 KB vs 16 KB): each of 8 values in {-1, 0, +1} is stored as code = val + 1 in {0, 1, 2}.
struct Iq1sPackGrid {
    uint16_t v[2048];
};
constexpr Iq1sPackGrid make_iq1s_pack_grid() noexcept {
    Iq1sPackGrid g{};
    for (int i = 0; i < 2048; i++) {
        const uint64_t raw = tona::tables::iq1s_grid[i];
        uint16_t p = 0;
        for (int j = 0; j < 8; j++) {
            const int8_t val = (int8_t)((raw >> (8 * j)) & 0xffu);
            p |= (uint16_t)((uint32_t)(val + 1) << (2 * j));
        }
        g.v[i] = p;
    }
    return g;
}
__constant__ constinit Iq1sPackGrid d_iq1s_pack = make_iq1s_pack_grid();
__shared__ __attribute__((aligned(16))) uint16_t lds_iq1s[2048];
__device__ __forceinline__ void load_iq1s_lds() {
    const uint4* const s = reinterpret_cast<const uint4*>(d_iq1s_pack.v);
    uint4* const d = reinterpret_cast<uint4*>(lds_iq1s);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) d[i] = s[i];
}

// Unpack four 2-bit ternary codes {0, 1, 2} from byte b into signed int8 {-1, 0, +1} without cross-byte borrow.
__device__ __forceinline__ int iq1s_unpack4(uint32_t b) {
    const uint32_t t = (b & 0x0Fu) | ((b & 0xF0u) << 12);
    const uint32_t w = (t & 0x00030003u) | ((t & 0x000C000Cu) << 6);
    return (int)(((w ^ 0x80808080u) - 0x01010101u) ^ 0x80808080u);
}

// Unpack four 2-bit ternary codes {0, 1, 2} from byte b directly into exact 8*(grid +- 1/8) = {-9,-7,-1,+1,+7,+9}:
// 8*c in {0, 8, 16}; subtracting 7 (pos delta) or 9 (neg delta) via ^0x80 never borrows across bytes.
__device__ __forceinline__ int iq1m_unpack4(uint32_t b, bool neg_delta) {
    const uint32_t t = (b & 0x0Fu) | ((b & 0xF0u) << 12);
    const uint32_t w8 = ((t & 0x00030003u) << 3) | ((t & 0x000C000Cu) << 9);
    const uint32_t d = neg_delta ? 0x09090909u : 0x07070707u;
    return (int)(((w8 ^ 0x80808080u) - d) ^ 0x80808080u);
}

// IQ2_XS, 74 bytes per 256: d, 32 x u16 (9-bit grid index, 7-bit sign index), 8 scale bytes (a nibble per 16 values).
template <>
__device__ __forceinline__ void decode_q8<17>(const uint8_t* row, int sub, const Tabs& tb, Dec& o) {
    const uint8_t* b = row + (sub / 8) * 74;
    const int ib = sub % 8;
    const int q0 = ld4_a2(b + 2 + 8 * ib), q1 = ld4_a2(b + 6 + 8 * ib);
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint32_t q = ((uint32_t)(l < 2 ? q0 : q1) >> (16 * (l & 1))) & 0xffffu;
        const uint64_t g = lds_iq2xs[q & 511];
        const uint64_t mk = tb.m3[q >> 9];
        o.w[2 * l] = apply_sign((uint32_t)g, (uint32_t)mk);
        o.w[2 * l + 1] = apply_sign((uint32_t)(g >> 32), (uint32_t)(mk >> 32));
    }
    const int sc = b[66 + ib];
    const float d = h2f(b) * 0.125f;
    o.s_lo = d * (float)(1 + 2 * (sc & 0xf)), o.s_hi = d * (float)(1 + 2 * (sc >> 4));
}

// IQ1_S, 50 bytes per 256: d, 32 x u8 (low index bits), 8 x u16 qh.
template <>
__device__ __forceinline__ void decode_q8<19>(const uint8_t* row, int sub, const Tabs&, Dec& o) {
    const uint8_t* b = row + (sub / 8) * 50;
    const int ib = sub % 8;
    const uint32_t qs = (uint32_t)ld4_a2(b + 2 + 4 * ib);
    const uint32_t qh = u16(b + 34 + 2 * ib);
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint32_t p = lds_iq1s[((qs >> 8 * l) & 0xff) | (((qh >> 3 * l) & 7) << 8)];
        o.w[2 * l] = iq1s_unpack4(p & 0xffu);
        o.w[2 * l + 1] = iq1s_unpack4(p >> 8);
    }
    const float s = h2f(b) * (float)(1 + 2 * (int)((qh >> 12) & 7));
    o.s_lo = o.s_hi = s;
    o.b_lo = o.b_hi = s * ((qh & 0x8000u) ? -0.125f : 0.125f);
}

// IQ1_M, 56 bytes per 256: 32 x u8 qs, 16 x u8 qh, 4 x u16 scales.
template <>
__device__ __forceinline__ void decode_q8<29>(const uint8_t* row, int sub, const Tabs&, Dec& o) {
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
        const uint32_t p = lds_iq1s[idx[l]];
        o.w[2 * l] = iq1m_unpack4(p & 0xffu, neg[l]);
        o.w[2 * l + 1] = iq1m_unpack4(p >> 8, neg[l]);
    }
}

}  // namespace
}  // namespace tona::gpu
