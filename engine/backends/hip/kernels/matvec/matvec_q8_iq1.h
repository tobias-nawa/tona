// int8 path: unpacking of IQ2_XS and IQ1_S (the Inkling expert formats beyond IQ2_XXS) into a Dec. Part of
// matvec_dev.h; do not include on its own.
#pragma once

#include "backends/hip/kernels/matvec/matvec_q8_core.h"
#include "gguf/quant_tables_iq1s.h"
#include "gguf/quant_tables_iq2xs.h"

namespace tona::gpu {
namespace {

// Grids constant-initialized in the code object of every unit that reads them (no upload, nothing in a unit that never
// uses them), like the IQ2_XXS grid (matvec_tables.h). Plain constant memory: a kernel with these loops pays the
// divergent lookups; moving them to LDS is a speed question, measured later.
struct Iq2xsGrid {
    uint64_t v[512];
};
constexpr Iq2xsGrid make_iq2xs_grid() noexcept {
    Iq2xsGrid g{};
    for (int i = 0; i < 512; i++) g.v[i] = tona::tables::iq2xs_grid[i];
    return g;
}
__constant__ constinit Iq2xsGrid d_iq2xs_grid = make_iq2xs_grid();
struct Iq1sGrid {
    uint64_t v[2048];
};
constexpr Iq1sGrid make_iq1s_grid() noexcept {
    Iq1sGrid g{};
    for (int i = 0; i < 2048; i++) g.v[i] = tona::tables::iq1s_grid[i];
    return g;
}
__constant__ constinit Iq1sGrid d_iq1s_grid = make_iq1s_grid();

// IQ2_XS, 74 bytes per 256: d, 32 x u16 (9-bit grid index, 7-bit sign index), 8 scale bytes (a nibble per 16 values).
// Sub-block ib is 4 u16 at 2 + 8 ib. Scale d / 8 times the odd integer 1 + 2 nibble (cpu/experts_decode.h,
// scales8<17>).
template <>
__device__ __forceinline__ void decode_q8<17>(const uint8_t* row, int sub, const Tabs& tb, Dec& o) {
    const uint8_t* b = row + (sub / 8) * 74;
    const int ib = sub % 8;
    const int q0 = ld4_a2(b + 2 + 8 * ib), q1 = ld4_a2(b + 6 + 8 * ib);
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint32_t q = ((uint32_t)(l < 2 ? q0 : q1) >> (16 * (l & 1))) & 0xffffu;
        const uint64_t g = d_iq2xs_grid.v[q & 511];
        const uint64_t mk = tb.m3[q >> 9];
        o.w[2 * l] = apply_sign((uint32_t)g, (uint32_t)mk);
        o.w[2 * l + 1] = apply_sign((uint32_t)(g >> 32), (uint32_t)(mk >> 32));
    }
    const int sc = b[66 + ib];
    const float d = h2f(b) * 0.125f;
    o.s_lo = d * (float)(1 + 2 * (sc & 0xf)), o.s_hi = d * (float)(1 + 2 * (sc >> 4));
}

// IQ1_S, 50 bytes per 256: d, 32 x u8 (low index bits), 8 x u16 qh. Sub-block ib: four 3-bit high index parts in qh
// bits 0..11, a 3-bit scale in bits 12..14 and the sign of the offset in bit 15. Grid values are -1, 0, 1; the value is
// d (1 + 2 scale) (grid + delta), delta = +-0.125, so the offset path of apply_q8 carries b = s delta.
template <>
__device__ __forceinline__ void decode_q8<19>(const uint8_t* row, int sub, const Tabs&, Dec& o) {
    const uint8_t* b = row + (sub / 8) * 50;
    const int ib = sub % 8;
    const uint32_t qs = (uint32_t)ld4_a2(b + 2 + 4 * ib);
    const uint32_t qh = u16(b + 34 + 2 * ib);
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint64_t g = d_iq1s_grid.v[((qs >> 8 * l) & 0xff) | (((qh >> 3 * l) & 7) << 8)];
        o.w[2 * l] = (int)(uint32_t)g;
        o.w[2 * l + 1] = (int)(uint32_t)(g >> 32);
    }
    const float s = h2f(b) * (float)(1 + 2 * (int)((qh >> 12) & 7));
    o.s_lo = o.s_hi = s;
    o.b_lo = o.b_hi = s * ((qh & 0x8000u) ? -0.125f : 0.125f);
}

// Pack four signed ternary bytes {-1, 0, +1} into exact 8*(grid +- 1/8) = {-9, -7, -1, +1, +7, +9} without cross-byte
// borrow: w8 = (g & 0x1f) << 3 gives {-8, 0, +8}, then | 0x01 adds +1 and ((^0x80) - 1) ^ 0x80 subtracts 1.
__device__ __forceinline__ int iq1m_pack4(uint32_t g, bool neg_delta) {
    const uint32_t w8 = (g & 0x1f1f1f1fu) << 3;
    return neg_delta ? (int)(((w8 ^ 0x80808080u) - 0x01010101u) ^ 0x80808080u) : (int)(w8 | 0x01010101u);
}

// IQ1_M, 56 bytes per 256: 32 x u8 qs, 16 x u8 qh, 4 x u16 scales. The f16 super-scale sits in the four high nibbles
// of scales[0..3]; sub-block ib has two 3-bit scales (lo/hi 16 weights) and four per-8-weight delta signs in qh.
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
        const uint64_t g = d_iq1s_grid.v[idx[l]];
        o.w[2 * l] = iq1m_pack4((uint32_t)g, neg[l]);
        o.w[2 * l + 1] = iq1m_pack4((uint32_t)(g >> 32), neg[l]);
    }
}

}  // namespace
}  // namespace tona::gpu
