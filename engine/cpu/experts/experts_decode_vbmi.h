// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// AVX-512 VBMI super-block unpacking for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S.
// Packs the grid tables at compile time (2 bits/weight for IQ2, 4 bits/weight for IQ3) so 64 lookups run in parallel
// via vpermi2b without scalar table loads, and computes even-parity signs via vpermi2b on ksigns_iq2xs[128].
// Produces the exact same magnitudes and sign masks as decode<T> in experts_decode.h. Internal to cpu/.
#pragma once

#include <immintrin.h>

#include <array>
#include <cstdint>

#include "cpu/experts/experts_decode.h"

namespace tona::cpu::detail::vbmi {

using namespace tona::tables;

struct Packed256 {
    alignas(64) std::array<uint8_t, 256> lo;
    alignas(64) std::array<uint8_t, 256> hi;
};

struct Packed512 {
    alignas(64) std::array<uint8_t, 512> lo;
    alignas(64) std::array<uint8_t, 512> hi;
};

struct Packed1024 {
    alignas(64) std::array<uint8_t, 1024> lo;
    alignas(64) std::array<uint8_t, 1024> hi;
};

constexpr uint8_t iq2_code(uint8_t v) { return v == 0x08 ? 0 : (v == 0x19 ? 1 : 2); }

constexpr uint8_t iq3xxs_code(uint8_t v) { return v == 0x3e ? 7 : static_cast<uint8_t>((v - 4) >> 3); }

template <typename Out, size_t N>
constexpr Out build_iq2_table(const uint64_t (&grid)[N]) {
    Out out{};
    for (size_t i = 0; i < N; i++) {
        const uint64_t g = grid[i];
        uint8_t lo = 0, hi = 0;
        for (int k = 0; k < 4; k++) {
            lo |= static_cast<uint8_t>(iq2_code(static_cast<uint8_t>(g >> (8 * k))) << (2 * k));
            hi |= static_cast<uint8_t>(iq2_code(static_cast<uint8_t>(g >> (8 * (k + 4)))) << (2 * k));
        }
        out.lo[i] = lo;
        out.hi[i] = hi;
    }
    return out;
}

constexpr Packed256 build_iq3xxs_table() {
    Packed256 out{};
    for (size_t i = 0; i < 256; i++) {
        const uint32_t g = iq3xxs_grid[i];
        const uint8_t c0 = iq3xxs_code(static_cast<uint8_t>(g));
        const uint8_t c1 = iq3xxs_code(static_cast<uint8_t>(g >> 8));
        const uint8_t c2 = iq3xxs_code(static_cast<uint8_t>(g >> 16));
        const uint8_t c3 = iq3xxs_code(static_cast<uint8_t>(g >> 24));
        out.lo[i] = static_cast<uint8_t>(c0 | (c1 << 4));
        out.hi[i] = static_cast<uint8_t>(c2 | (c3 << 4));
    }
    return out;
}

constexpr Packed512 build_iq3s_table() {
    Packed512 out{};
    for (size_t i = 0; i < 512; i++) {
        const uint32_t g = iq3s_grid[i];
        out.lo[i] = static_cast<uint8_t>((g & 0x0fU) | (((g >> 8) & 0x0fU) << 4));
        out.hi[i] = static_cast<uint8_t>(((g >> 16) & 0x0fU) | (((g >> 24) & 0x0fU) << 4));
    }
    return out;
}

struct alignas(64) Signs128 {
    std::array<uint8_t, 128> b;
};

constexpr Signs128 build_signs_table() {
    Signs128 out{};
    for (size_t i = 0; i < 128; i++) out.b[i] = ksigns_iq2xs[i];
    return out;
}

struct alignas(64) Perm64 {
    std::array<uint8_t, 64> b;
};

// Interleave lo[base..base+31] and hi[base..base+31] into {lo[0], hi[0], ..., lo[31], hi[31]}.
constexpr Perm64 build_interleave32(uint8_t base) {
    Perm64 out{};
    for (size_t k = 0; k < 32; k++) {
        out.b[2 * k] = static_cast<uint8_t>(base + k);
        out.b[2 * k + 1] = static_cast<uint8_t>(64 + base + k);
    }
    return out;
}

inline constexpr Packed256 kIq2xxs = build_iq2_table<Packed256>(iq2xxs_grid);
inline constexpr Packed512 kIq2xs = build_iq2_table<Packed512>(iq2xs_grid);
inline constexpr Packed1024 kIq2s = build_iq2_table<Packed1024>(iq2s_grid);
inline constexpr Packed256 kIq3xxs = build_iq3xxs_table();
inline constexpr Packed512 kIq3s = build_iq3s_table();
inline constexpr Signs128 kSigns = build_signs_table();
inline constexpr Perm64 kInterleave0 = build_interleave32(0);
inline constexpr Perm64 kInterleave1 = build_interleave32(32);

[[gnu::always_inline]] inline __m512i lookup_u8_256(const uint8_t* tab, __m512i idx, __mmask64 k7) {
    const __m512i t0 = _mm512_load_si512(tab);
    const __m512i t1 = _mm512_load_si512(tab + 64);
    const __m512i t2 = _mm512_load_si512(tab + 128);
    const __m512i t3 = _mm512_load_si512(tab + 192);
    const __m512i p0 = _mm512_permutex2var_epi8(t0, idx, t1);
    const __m512i p1 = _mm512_permutex2var_epi8(t2, idx, t3);
    return _mm512_mask_mov_epi8(p0, k7, p1);
}

[[gnu::always_inline]] inline __m512i lookup_u8_512(const uint8_t* tab, __m512i idx, __mmask64 k7, __mmask64 k8) {
    const __m512i lo = lookup_u8_256(tab, idx, k7);
    const __m512i hi = lookup_u8_256(tab + 256, idx, k7);
    return _mm512_mask_mov_epi8(lo, k8, hi);
}

[[gnu::always_inline]] inline __m512i lookup_u8_1024(const uint8_t* tab, __m512i idx, __mmask64 k7, __mmask64 k8,
                                                     __mmask64 k9) {
    const __m512i lo = lookup_u8_512(tab, idx, k7, k8);
    const __m512i hi = lookup_u8_512(tab + 512, idx, k7, k8);
    return _mm512_mask_mov_epi8(lo, k9, hi);
}

[[gnu::always_inline]] inline __m512i lookup_signs(__m512i sidx) {
    const __m512i s0 = _mm512_load_si512(kSigns.b.data());
    const __m512i s1 = _mm512_load_si512(kSigns.b.data() + 64);
    return _mm512_permutex2var_epi8(s0, sidx, s1);
}

// Expand 64 bytes of 2-bit IQ2 codes (256 weights = 8 uint64 lanes) into four 64-weight magnitude vectors.
[[gnu::always_inline]] inline void unpack_iq2_superblock(__m512i packed, Dec (&o)[4]) {
    const __m512i ctl =
        _mm512_set_epi64(0x3e3c3a3836343230LL, 0x2e2c2a2826242220LL, 0x1e1c1a1816141210LL, 0x0e0c0a0806040200LL,
                         0x3e3c3a3836343230LL, 0x2e2c2a2826242220LL, 0x1e1c1a1816141210LL, 0x0e0c0a0806040200LL);
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0x08, 0x19, 0x2b, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    const __m512i s0 = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 0, 0, 0, 1, 1, 1, 1), packed);
    const __m512i s1 = _mm512_permutexvar_epi64(_mm512_setr_epi64(2, 2, 2, 2, 3, 3, 3, 3), packed);
    const __m512i s2 = _mm512_permutexvar_epi64(_mm512_setr_epi64(4, 4, 4, 4, 5, 5, 5, 5), packed);
    const __m512i s3 = _mm512_permutexvar_epi64(_mm512_setr_epi64(6, 6, 6, 6, 7, 7, 7, 7), packed);
    o[0].u = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_multishift_epi64_epi8(ctl, s0), m3));
    o[1].u = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_multishift_epi64_epi8(ctl, s1), m3));
    o[2].u = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_multishift_epi64_epi8(ctl, s2), m3));
    o[3].u = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_multishift_epi64_epi8(ctl, s3), m3));
}

// Interleave 4 byte vectors (v0, v1, v2, v3) whose 32-bit dwords were transposed by (0,4,8,12,...) into linear
// 64-weight magnitude vectors o[0..3].u.
[[gnu::always_inline]] inline void interleave4(__m512i v0, __m512i v1, __m512i v2, __m512i v3, Dec (&o)[4]) {
    const __m512i p01_lo = _mm512_unpacklo_epi8(v0, v1);
    const __m512i p01_hi = _mm512_unpackhi_epi8(v0, v1);
    const __m512i p23_lo = _mm512_unpacklo_epi8(v2, v3);
    const __m512i p23_hi = _mm512_unpackhi_epi8(v2, v3);
    o[0].u = _mm512_unpacklo_epi16(p01_lo, p23_lo);
    o[1].u = _mm512_unpackhi_epi16(p01_lo, p23_lo);
    o[2].u = _mm512_unpacklo_epi16(p01_hi, p23_hi);
    o[3].u = _mm512_unpackhi_epi16(p01_hi, p23_hi);
}

// Extract 4 x 64-bit sign masks directly via GPRs (avoids stack store-forwarding stall).
[[gnu::always_inline]] inline void unpack_neg4(__m256i sbytes, Dec (&o)[4]) {
    const __m128i lo = _mm256_castsi256_si128(sbytes);
    const __m128i hi = _mm256_extracti128_si256(sbytes, 1);
    o[0].neg = static_cast<__mmask64>(_mm_cvtsi128_si64(lo));
    o[1].neg = static_cast<__mmask64>(_mm_extract_epi64(lo, 1));
    o[2].neg = static_cast<__mmask64>(_mm_cvtsi128_si64(hi));
    o[3].neg = static_cast<__mmask64>(_mm_extract_epi64(hi, 1));
}

[[gnu::always_inline]] inline void load_neg4(const uint8_t* p, Dec (&o)[4]) {
    o[0].neg = ld64(p);
    o[1].neg = ld64(p + 8);
    o[2].neg = ld64(p + 16);
    o[3].neg = ld64(p + 24);
}

// Pair of packed IQ2 super-blocks (two rows sharing every vpermi2b table lookup).
struct Iq2Pair {
    __m512i packed[2];
    __m256i neg[2];
    __m256 sl[2];
};

template <uint32_t T>
inline constexpr bool kHasVbmiPair = T == 16 || T == 17 || T == 22;

template <uint32_t T>
inline constexpr bool kHasVbmiSingle = T == 16 || T == 17 || T == 18 || T == 21 || T == 22;

// IQ2_XXS: 2 rows at once (64 indices -> 2 packed super-blocks + 2x4 sign masks + scales reused from aux).
[[gnu::always_inline]] inline void decode_pair_iq2xxs(const uint8_t* r0, const uint8_t* r1, int64_t s0, Iq2Pair& out) {
    const uint8_t* b0 = r0 + (s0 / 8) * 66;
    const uint8_t* b1 = r1 + (s0 / 8) * 66;
    const __m512i raw0 = _mm512_loadu_si512(b0 + 2);
    const __m512i raw1 = _mm512_loadu_si512(b1 + 2);
    const __m512i p_q = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i p_a = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    const __m512i idx = _mm512_permutex2var_epi32(raw0, p_q, raw1);
    const __mmask64 k7 = _mm512_movepi8_mask(idx);
    const __m512i lo = lookup_u8_256(kIq2xxs.lo.data(), idx, k7);
    const __m512i hi = lookup_u8_256(kIq2xxs.hi.data(), idx, k7);
    out.packed[0] = _mm512_permutex2var_epi8(lo, _mm512_load_si512(kInterleave0.b.data()), hi);
    out.packed[1] = _mm512_permutex2var_epi8(lo, _mm512_load_si512(kInterleave1.b.data()), hi);

    const __m512i aux = _mm512_permutex2var_epi32(raw0, p_a, raw1);
    const __m512i ctl_s = _mm512_set1_epi64(0x352e2720150e0700LL);
    const __m512i sidx = _mm512_and_si512(_mm512_multishift_epi64_epi8(ctl_s, aux), _mm512_set1_epi8(0x7f));
    const __m512i sb = lookup_signs(sidx);
    out.neg[0] = _mm512_castsi512_si256(sb);
    out.neg[1] = _mm512_extracti64x4_epi64(sb, 1);
    const __m512i sc = _mm512_srli_epi32(aux, 28);
    out.sl[0] = odd_scale(_mm512_castsi512_si256(sc), fp16(b0) * 0.125f);
    out.sl[1] = odd_scale(_mm512_extracti64x4_epi64(sc, 1), fp16(b1) * 0.125f);
}

// IQ2_XS: 2 rows at once (64 x 9-bit indices + 64 x 7-bit sign indices).
[[gnu::always_inline]] inline void decode_pair_iq2xs(const uint8_t* r0, const uint8_t* r1, int64_t s0, Iq2Pair& out) {
    const int64_t off = (s0 / 8) * 74 + 2;
    const __m512i raw0 = _mm512_loadu_si512(r0 + off);
    const __m512i raw1 = _mm512_loadu_si512(r1 + off);
    const __m512i idx =
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi16_epi8(raw0)), _mm512_cvtepi16_epi8(raw1), 1);
    const __mmask64 k7 = _mm512_movepi8_mask(idx);
    const __m512i bit8 = _mm512_set1_epi16(0x100);
    const __mmask64 k8 = static_cast<__mmask64>(_mm512_test_epi16_mask(raw0, bit8)) |
                         (static_cast<__mmask64>(_mm512_test_epi16_mask(raw1, bit8)) << 32);
    const __m512i lo = lookup_u8_512(kIq2xs.lo.data(), idx, k7, k8);
    const __m512i hi = lookup_u8_512(kIq2xs.hi.data(), idx, k7, k8);
    out.packed[0] = _mm512_permutex2var_epi8(lo, _mm512_load_si512(kInterleave0.b.data()), hi);
    out.packed[1] = _mm512_permutex2var_epi8(lo, _mm512_load_si512(kInterleave1.b.data()), hi);

    const __m512i sidx = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi16_epi8(_mm512_srli_epi16(raw0, 9))),
                                            _mm512_cvtepi16_epi8(_mm512_srli_epi16(raw1, 9)), 1);
    const __m512i sb = lookup_signs(sidx);
    out.neg[0] = _mm512_castsi512_si256(sb);
    out.neg[1] = _mm512_extracti64x4_epi64(sb, 1);
}

// IQ2_S: 2 rows at once (64 x 10-bit indices via pext masks; signs loaded directly from memory per row).
[[gnu::always_inline]] inline void decode_pair_iq2s(const uint8_t* r0, const uint8_t* r1, int64_t s0, Iq2Pair& out) {
    const uint8_t* b0 = r0 + (s0 / 8) * 82;
    const uint8_t* b1 = r1 + (s0 / 8) * 82;
    const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2));
    const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + 2));
    const __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
    const __mmask64 k7 = _mm512_movepi8_mask(idx);
    const uint64_t qh0 = ld64(b0 + 66), qh1 = ld64(b1 + 66);
    constexpr uint64_t kEven = 0x5555555555555555ULL;
    constexpr uint64_t kOdd = 0xAAAAAAAAAAAAAAAAULL;
    const __mmask64 k8 = _pext_u64(qh0, kEven) | (_pext_u64(qh1, kEven) << 32);
    const __mmask64 k9 = _pext_u64(qh0, kOdd) | (_pext_u64(qh1, kOdd) << 32);
    const __m512i lo = lookup_u8_1024(kIq2s.lo.data(), idx, k7, k8, k9);
    const __m512i hi = lookup_u8_1024(kIq2s.hi.data(), idx, k7, k8, k9);
    out.packed[0] = _mm512_permutex2var_epi8(lo, _mm512_load_si512(kInterleave0.b.data()), hi);
    out.packed[1] = _mm512_permutex2var_epi8(lo, _mm512_load_si512(kInterleave1.b.data()), hi);
}

template <uint32_t T>
[[gnu::always_inline]] inline void decode_pair(const uint8_t* r0, const uint8_t* r1, int64_t s0, Iq2Pair& out) {
    if constexpr (T == 16)
        decode_pair_iq2xxs(r0, r1, s0, out);
    else if constexpr (T == 17)
        decode_pair_iq2xs(r0, r1, s0, out);
    else if constexpr (T == 22)
        decode_pair_iq2s(r0, r1, s0, out);
}

template <uint32_t T>
[[gnu::always_inline]] inline void unpack_pair_row(const Iq2Pair& pair, int k, const uint8_t* row, int64_t s0,
                                                   Dec (&o)[4]) {
    unpack_iq2_superblock(pair.packed[k], o);
    if constexpr (T == 22)
        load_neg4(row + (s0 / 8) * 82 + 34, o);
    else
        unpack_neg4(pair.neg[k], o);
}

// Single-row super-block decoders (all 256 values = 4 ZMMs).
template <uint32_t T>
[[gnu::always_inline]] inline void decode4(const uint8_t* row, int64_t s0, Dec (&o)[4]);

template <>
[[gnu::always_inline]] inline void decode4<16>(const uint8_t* row, int64_t s0, Dec (&o)[4]) {
    Iq2Pair p;
    decode_pair_iq2xxs(row, row, s0, p);
    unpack_pair_row<16>(p, 0, row, s0, o);
}

template <>
[[gnu::always_inline]] inline void decode4<17>(const uint8_t* row, int64_t s0, Dec (&o)[4]) {
    Iq2Pair p;
    decode_pair_iq2xs(row, row, s0, p);
    unpack_pair_row<17>(p, 0, row, s0, o);
}

template <>
[[gnu::always_inline]] inline void decode4<22>(const uint8_t* row, int64_t s0, Dec (&o)[4]) {
    Iq2Pair p;
    decode_pair_iq2s(row, row, s0, p);
    unpack_pair_row<22>(p, 0, row, s0, o);
}

template <>
[[gnu::always_inline]] inline void decode4<18>(const uint8_t* row, int64_t s0, Dec (&o)[4]) {  // IQ3_XXS
    const uint8_t* b = row + (s0 / 8) * 98;
    const __m512i tr = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m512i qs = _mm512_permutexvar_epi32(tr, _mm512_loadu_si512(b + 2));
    const __mmask64 k7 = _mm512_movepi8_mask(qs);
    const __m512i lo = lookup_u8_256(kIq3xxs.lo.data(), qs, k7);
    const __m512i hi = lookup_u8_256(kIq3xxs.hi.data(), qs, k7);
    const __m512i m0f = _mm512_set1_epi8(0x0f);
    const __m512i lut =
        _mm512_broadcast_i32x4(_mm_setr_epi8(0x04, 0x0c, 0x14, 0x1c, 0x24, 0x2c, 0x34, 0x3e, 0, 0, 0, 0, 0, 0, 0, 0));
    const __m512i v0 = _mm512_shuffle_epi8(lut, _mm512_and_si512(lo, m0f));
    const __m512i v1 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(lo, 4), m0f));
    const __m512i v2 = _mm512_shuffle_epi8(lut, _mm512_and_si512(hi, m0f));
    const __m512i v3 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(hi, 4), m0f));
    interleave4(v0, v1, v2, v3, o);

    const __m256i aux256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 66));
    const __m512i aux = _mm512_castsi256_si512(aux256);
    const __m512i ctl_s = _mm512_set1_epi64(0x352e2720150e0700LL);
    const __m512i sidx = _mm512_and_si512(_mm512_multishift_epi64_epi8(ctl_s, aux), _mm512_set1_epi8(0x7f));
    unpack_neg4(_mm512_castsi512_si256(lookup_signs(sidx)), o);
}

template <>
[[gnu::always_inline]] inline void decode4<21>(const uint8_t* row, int64_t s0, Dec (&o)[4]) {  // IQ3_S
    const uint8_t* b = row + (s0 / 8) * 110;
    const __m512i qs = _mm512_loadu_si512(b + 2);
    const __mmask64 k7 = _mm512_movepi8_mask(qs);
    const __mmask64 k8 = ld64(b + 66);
    const __m512i tr = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m512i lo = _mm512_permutexvar_epi32(tr, lookup_u8_512(kIq3s.lo.data(), qs, k7, k8));
    const __m512i hi = _mm512_permutexvar_epi32(tr, lookup_u8_512(kIq3s.hi.data(), qs, k7, k8));
    const __m512i m0f = _mm512_set1_epi8(0x0f);
    // IQ3_S magnitudes are odd integers 1..15, stored directly as 4-bit nibbles without a secondary LUT.
    const __m512i v0 = _mm512_and_si512(lo, m0f);
    const __m512i v1 = _mm512_and_si512(_mm512_srli_epi16(lo, 4), m0f);
    const __m512i v2 = _mm512_and_si512(hi, m0f);
    const __m512i v3 = _mm512_and_si512(_mm512_srli_epi16(hi, 4), m0f);
    interleave4(v0, v1, v2, v3, o);
    load_neg4(b + 74, o);
}

}  // namespace tona::cpu::detail::vbmi
