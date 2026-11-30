// AVX2+FMA+BMI2+F16C (x86-64-v3) unpacking of expert weight formats for cpu/experts_avx2.cpp.
// Produces the exact same magnitudes, sign masks and scales as experts_decode.h so AVX2 and AVX-512 stay bit-identical.
#pragma once

#include <immintrin.h>

#include <cstdint>
#include <cstring>

#include "model/quant_tables.h"
#include "model/quant_tables_iq1s.h"
#include "model/quant_tables_iq2xs.h"

namespace tona::cpu::detail::avx2_dec {

using namespace tona::tables;

inline float fp16(const uint8_t* p) {
    _Float16 h;
    std::memcpy(&h, p, 2);
    return static_cast<float>(h);
}
inline uint32_t ld32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline uint64_t ld64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

// Two 32-value sub-blocks (sub, sub + 1): unsigned magnitudes u0, u1 in [0, 127] and 32-bit sign masks neg0, neg1.
struct Dec256 {
    __m256i u0, u1;
    uint32_t neg0, neg1;
};

// IQ3_XXS / IQ2_XXS: 4 x 7 sign bits, the 8th bit of each byte is even parity
[[gnu::always_inline]] inline uint32_t even_signs(uint32_t aux) {
    const uint32_t x = _pdep_u32(aux, 0x7f7f7f7f);
    uint32_t p = x ^ (x >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return x | ((p & 0x01010101u) << 7);
}

template <uint32_t T>
[[gnu::always_inline]] inline void decode(const uint8_t* row, int64_t sub, Dec256& o);

template <>
[[gnu::always_inline]] inline void decode<22>(const uint8_t* row, int64_t sub, Dec256& o) {  // IQ2_S, 82 B / 256
    const uint8_t* b = row + (sub / 8) * 82;
    const int64_t ib = sub % 8;
    const uint16_t qh2 = static_cast<uint16_t>(b[66 + ib] | (b[67 + ib] << 8));
    const __m256i hi = _mm256_slli_epi32(
        _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(qh2), _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
                         _mm256_set1_epi32(3)),
        8);
    const __m256i idx =
        _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + 2 + 4 * ib))), hi);
    alignas(32) uint32_t id[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(id), idx);
    o.u0 = _mm256_set_epi64x(static_cast<long long>(iq2s_grid[id[3]]), static_cast<long long>(iq2s_grid[id[2]]),
                             static_cast<long long>(iq2s_grid[id[1]]), static_cast<long long>(iq2s_grid[id[0]]));
    o.u1 = _mm256_set_epi64x(static_cast<long long>(iq2s_grid[id[7]]), static_cast<long long>(iq2s_grid[id[6]]),
                             static_cast<long long>(iq2s_grid[id[5]]), static_cast<long long>(iq2s_grid[id[4]]));
    const uint64_t neg = ld64(b + 34 + 4 * ib);
    o.neg0 = static_cast<uint32_t>(neg);
    o.neg1 = static_cast<uint32_t>(neg >> 32);
}

template <>
[[gnu::always_inline]] inline void decode<16>(const uint8_t* row, int64_t sub, Dec256& o) {  // IQ2_XXS, 66 B / 256
    const uint8_t* q = row + (sub / 8) * 66 + 2 + 8 * (sub % 8);
    const uint8_t* r = q + 8;
    o.u0 = _mm256_set_epi64x(static_cast<long long>(iq2xxs_grid[q[3]]), static_cast<long long>(iq2xxs_grid[q[2]]),
                             static_cast<long long>(iq2xxs_grid[q[1]]), static_cast<long long>(iq2xxs_grid[q[0]]));
    o.u1 = _mm256_set_epi64x(static_cast<long long>(iq2xxs_grid[r[3]]), static_cast<long long>(iq2xxs_grid[r[2]]),
                             static_cast<long long>(iq2xxs_grid[r[1]]), static_cast<long long>(iq2xxs_grid[r[0]]));
    o.neg0 = even_signs(ld32(q + 4));
    o.neg1 = even_signs(ld32(r + 4));
}

template <>
[[gnu::always_inline]] inline void decode<17>(const uint8_t* row, int64_t sub, Dec256& o) {  // IQ2_XS, 74 B / 256
    const uint8_t* q = row + (sub / 8) * 74 + 2 + 8 * (sub % 8);
    uint16_t v[8];
    std::memcpy(v, q, 16);
    auto g = [&](int k) { return static_cast<long long>(iq2xs_grid[v[k] & 511]); };
    o.u0 = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
    o.u1 = _mm256_set_epi64x(g(7), g(6), g(5), g(4));
    auto aux = [&](int k) {
        return static_cast<uint32_t>((v[k] >> 9) | (v[k + 1] >> 9) << 7 | (v[k + 2] >> 9) << 14 |
                                     (v[k + 3] >> 9) << 21);
    };
    o.neg0 = even_signs(aux(0));
    o.neg1 = even_signs(aux(4));
}

// IQ1_S: values -1, 0, 1 stored as bytes; magnitude |g|, sign mask of the bytes below 0 (offset: scales_bias8<19>)
template <>
[[gnu::always_inline]] inline void decode<19>(const uint8_t* row, int64_t sub, Dec256& o) {  // IQ1_S, 50 B / 256
    const uint8_t* b = row + (sub / 8) * 50;
    const int64_t ib = sub % 8;
    long long g[8];
    for (int k = 0; k < 2; k++) {
        const uint8_t* qs = b + 2 + 4 * (ib + k);
        const uint32_t qh = static_cast<uint32_t>(b[34 + 2 * (ib + k)] | b[35 + 2 * (ib + k)] << 8);
        for (int l = 0; l < 4; l++)
            g[4 * k + l] = static_cast<long long>(iq1s_grid[qs[l] | (((qh >> 3 * l) & 7) << 8)]);
    }
    const __m256i w0 = _mm256_set_epi64x(g[3], g[2], g[1], g[0]), w1 = _mm256_set_epi64x(g[7], g[6], g[5], g[4]);
    o.u0 = _mm256_abs_epi8(w0);
    o.u1 = _mm256_abs_epi8(w1);
    o.neg0 = static_cast<uint32_t>(_mm256_movemask_epi8(w0));
    o.neg1 = static_cast<uint32_t>(_mm256_movemask_epi8(w1));
}

template <>
[[gnu::always_inline]] inline void decode<18>(const uint8_t* row, int64_t sub, Dec256& o) {  // IQ3_XXS, 98 B / 256
    const uint8_t* b = row + (sub / 8) * 98;
    const int64_t ib = sub % 8;
    const uint8_t* q = b + 2 + 8 * ib;
    o.u0 = _mm256_set_epi32(static_cast<int>(iq3xxs_grid[q[7]]), static_cast<int>(iq3xxs_grid[q[6]]),
                            static_cast<int>(iq3xxs_grid[q[5]]), static_cast<int>(iq3xxs_grid[q[4]]),
                            static_cast<int>(iq3xxs_grid[q[3]]), static_cast<int>(iq3xxs_grid[q[2]]),
                            static_cast<int>(iq3xxs_grid[q[1]]), static_cast<int>(iq3xxs_grid[q[0]]));
    o.u1 = _mm256_set_epi32(static_cast<int>(iq3xxs_grid[q[15]]), static_cast<int>(iq3xxs_grid[q[14]]),
                            static_cast<int>(iq3xxs_grid[q[13]]), static_cast<int>(iq3xxs_grid[q[12]]),
                            static_cast<int>(iq3xxs_grid[q[11]]), static_cast<int>(iq3xxs_grid[q[10]]),
                            static_cast<int>(iq3xxs_grid[q[9]]), static_cast<int>(iq3xxs_grid[q[8]]));
    o.neg0 = even_signs(ld32(b + 66 + 4 * ib));
    o.neg1 = even_signs(ld32(b + 70 + 4 * ib));
}

template <>
[[gnu::always_inline]] inline void decode<21>(const uint8_t* row, int64_t sub, Dec256& o) {  // IQ3_S, 110 B / 256
    const uint8_t* b = row + (sub / 8) * 110;
    const int64_t ib = sub % 8;
    const uint8_t* q = b + 2 + 8 * ib;
    auto g = [&](int k) { return static_cast<int>(iq3s_grid[q[k] | (((b[66 + ib + k / 8] >> (k % 8)) & 1) << 8)]); };
    o.u0 = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
    o.u1 = _mm256_set_epi32(g(15), g(14), g(13), g(12), g(11), g(10), g(9), g(8));
    const uint64_t neg = ld64(b + 74 + 4 * ib);
    o.neg0 = static_cast<uint32_t>(neg);
    o.neg1 = static_cast<uint32_t>(neg >> 32);
}

[[gnu::always_inline]] inline __m256i iq4_values(const uint8_t* qs) {
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i m = _mm_set1_epi8(0x0f);
    const __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q, 4), m), _mm_and_si128(q, m));
    const __m256i tab = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl)));
    return _mm256_shuffle_epi8(tab, idx);
}

[[gnu::always_inline]] inline void iq4_pair(const uint8_t* q0, const uint8_t* q1, Dec256& o) {
    const __m256i w0 = iq4_values(q0), w1 = iq4_values(q1);
    o.u0 = _mm256_abs_epi8(w0);
    o.u1 = _mm256_abs_epi8(w1);
    o.neg0 = static_cast<uint32_t>(_mm256_movemask_epi8(w0));
    o.neg1 = static_cast<uint32_t>(_mm256_movemask_epi8(w1));
}

template <>
[[gnu::always_inline]] inline void decode<20>(const uint8_t* row, int64_t sub, Dec256& o) {  // IQ4_NL, 18 B / 32
    const uint8_t* b = row + sub * 18;
    iq4_pair(b + 2, b + 20, o);
}

template <>
[[gnu::always_inline]] inline void decode<23>(const uint8_t* row, int64_t sub, Dec256& o) {  // IQ4_XS, 136 B / 256
    const uint8_t* b = row + (sub / 8) * 136;
    const int64_t ib = sub % 8;
    iq4_pair(b + 8 + 16 * ib, b + 24 + 16 * ib, o);
}

// Expand 8 bytes of 2-bit packed values (32 values) into 32 bytes in [0, 3]
[[gnu::always_inline]] inline __m256i unpack_q2_32(const uint8_t* p) {
    const __m256i b = _mm256_broadcastq_epi64(_mm_cvtsi64_si128(static_cast<long long>(ld64(p))));
    const __m256i shuf = _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6,
                                          6, 6, 7, 7, 7, 7);
    const __m256i v = _mm256_shuffle_epi8(b, shuf);
    const __m256i b0 = _mm256_and_si256(v, _mm256_set1_epi32(0x00000003));
    const __m256i b1 = _mm256_and_si256(_mm256_srli_epi32(v, 2), _mm256_set1_epi32(0x00000300));
    const __m256i b2 = _mm256_and_si256(_mm256_srli_epi32(v, 4), _mm256_set1_epi32(0x00030000));
    const __m256i b3 = _mm256_and_si256(_mm256_srli_epi32(v, 6), _mm256_set1_epi32(0x03000000));
    return _mm256_or_si256(_mm256_or_si256(b0, b1), _mm256_or_si256(b2, b3));
}

template <>
[[gnu::always_inline]] inline void decode<42>(const uint8_t* row, int64_t sub, Dec256& o) {  // Q2_0, 18 B / 64
    const uint8_t* b = row + (sub / 2) * 18;
    o.u0 = unpack_q2_32(b + 2);
    o.u1 = unpack_q2_32(b + 10);
    o.neg0 = 0;
    o.neg1 = 0;
}

template <>
[[gnu::always_inline]] inline void decode<12>(const uint8_t* row, int64_t sub, Dec256& o) {  // Q4_K, 144 B / 256
    const uint8_t* b = row + (sub / 8) * 144;
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 16 + 32 * ((sub % 8) / 2)));
    const __m256i m = _mm256_set1_epi8(0x0f);
    o.u0 = _mm256_and_si256(q, m);
    o.u1 = _mm256_and_si256(_mm256_srli_epi16(q, 4), m);
    o.neg0 = 0;
    o.neg1 = 0;
}

template <>
[[gnu::always_inline]] inline void decode<14>(const uint8_t* row, int64_t sub, Dec256& o) {  // Q6_K, 210 B / 256
    const uint8_t* b = row + (sub / 8) * 210;
    const int64_t ib = sub % 8;
    const int p = static_cast<int>(ib % 4);
    const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 64 * (ib / 4)));
    const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 64 * (ib / 4) + 32));
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i lo0 = _mm256_and_si256(p >= 2 ? _mm256_srli_epi16(ql0, 4) : ql0, m0f);
    const __m256i lo1 = _mm256_and_si256(p >= 2 ? _mm256_srli_epi16(ql1, 4) : ql1, m0f);
    const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 128 + 32 * (ib / 4)));
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i hi0 = _mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * p)), m03);
    const __m256i hi1 = _mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * p + 2)), m03);
    o.u0 = _mm256_or_si256(lo0, _mm256_slli_epi16(hi0, 4));
    o.u1 = _mm256_or_si256(lo1, _mm256_slli_epi16(hi1, 4));
    o.neg0 = 0;
    o.neg1 = 0;
}

template <uint32_t T>
[[gnu::always_inline]] inline void scales8(const uint8_t* row, int64_t s0, int nsub, __m256& SL, __m256& SH);

[[gnu::always_inline]] inline __m256i nibbles8(const uint8_t* p) {
    const __m256i v = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(
        _mm_cvtsi32_si128(static_cast<int>(ld32(p))), _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0)));
    return _mm256_and_si256(_mm256_srlv_epi32(v, _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4)), _mm256_set1_epi32(0xf));
}
[[gnu::always_inline]] inline __m256 odd_scale(__m256i k, float d) {
    return _mm256_mul_ps(_mm256_set1_ps(d),
                         _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_slli_epi32(k, 1), _mm256_set1_epi32(1))));
}

template <>
[[gnu::always_inline]] inline void scales8<22>(const uint8_t* row, int64_t s0, int, __m256& SL, __m256& SH) {
    const uint8_t* b = row + (s0 / 8) * 82;
    const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + 74)));
    const float d = fp16(b) * 0.125f;
    SL = odd_scale(_mm256_and_si256(v, _mm256_set1_epi32(0xf)), d);
    SH = odd_scale(_mm256_srli_epi32(v, 4), d);
}
template <>
[[gnu::always_inline]] inline void scales8<17>(const uint8_t* row, int64_t s0, int, __m256& SL, __m256& SH) {
    const uint8_t* b = row + (s0 / 8) * 74;
    const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + 66)));
    const float d = fp16(b) * 0.125f;
    SL = odd_scale(_mm256_and_si256(v, _mm256_set1_epi32(0xf)), d);
    SH = odd_scale(_mm256_srli_epi32(v, 4), d);
}
template <>
[[gnu::always_inline]] inline void scales8<16>(const uint8_t* row, int64_t s0, int, __m256& SL, __m256& SH) {
    const uint8_t* b = row + (s0 / 8) * 66;
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 2));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 34));
    // Odd 32-bit lanes of each 8-byte group hold the 4-bit scale in bits 28..31
    const __m256 hi = _mm256_shuffle_ps(_mm256_castsi256_ps(v0), _mm256_castsi256_ps(v1), 0xdd);
    const __m256i d = _mm256_permute4x64_epi64(_mm256_castps_si256(hi), 0xd8);
    SL = SH = odd_scale(_mm256_srli_epi32(d, 28), fp16(b) * 0.125f);
}
template <>
[[gnu::always_inline]] inline void scales8<18>(const uint8_t* row, int64_t s0, int, __m256& SL, __m256& SH) {
    const uint8_t* b = row + (s0 / 8) * 98;
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 66));
    SL = SH = odd_scale(_mm256_srli_epi32(a, 28), fp16(b) * 0.25f);
}
template <>
[[gnu::always_inline]] inline void scales8<21>(const uint8_t* row, int64_t s0, int, __m256& SL, __m256& SH) {
    const uint8_t* b = row + (s0 / 8) * 110;
    SL = SH = odd_scale(nibbles8(b + 106), fp16(b));
}
template <>
[[gnu::always_inline]] inline void scales8<23>(const uint8_t* row, int64_t s0, int, __m256& SL, __m256& SH) {
    const uint8_t* b = row + (s0 / 8) * 136;
    const __m256i hi = _mm256_and_si256(
        _mm256_srlv_epi32(_mm256_set1_epi32(b[2] | (b[3] << 8)), _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
        _mm256_set1_epi32(3));
    const __m256i ls = _mm256_or_si256(nibbles8(b + 4), _mm256_slli_epi32(hi, 4));
    SL = SH = _mm256_mul_ps(_mm256_set1_ps(fp16(b)), _mm256_cvtepi32_ps(_mm256_sub_epi32(ls, _mm256_set1_epi32(32))));
}
template <>
[[gnu::always_inline]] inline void scales8<20>(const uint8_t* row, int64_t s0, int nsub, __m256& SL, __m256& SH) {
    __m128i h = _mm_setzero_si128();
    const uint8_t* b = row + s0 * 18;
    auto u16 = [&](int64_t k) { return k < nsub ? (b[18 * k] | (b[18 * k + 1] << 8)) : 0; };
    h = _mm_insert_epi16(h, u16(0), 0), h = _mm_insert_epi16(h, u16(1), 1), h = _mm_insert_epi16(h, u16(2), 2);
    h = _mm_insert_epi16(h, u16(3), 3), h = _mm_insert_epi16(h, u16(4), 4), h = _mm_insert_epi16(h, u16(5), 5);
    h = _mm_insert_epi16(h, u16(6), 6), h = _mm_insert_epi16(h, u16(7), 7);
    SL = SH = _mm256_cvtph_ps(h);
}
template <>
[[gnu::always_inline]] inline void scales8<42>(const uint8_t* row, int64_t s0, int nsub, __m256& SL, __m256& SH) {
    const uint8_t* b = row + (s0 / 2) * 18;
    auto u16 = [&](int64_t k) { return 2 * k < nsub ? (b[18 * k] | (b[18 * k + 1] << 8)) : 0; };
    __m128i h = _mm_cvtsi32_si128(u16(0) | u16(1) << 16);
    h = _mm_insert_epi32(h, u16(2) | u16(3) << 16, 1);
    h = _mm_unpacklo_epi16(h, h);
    SL = SH = _mm256_cvtph_ps(h);
}

template <uint32_t T>
[[gnu::always_inline]] inline void scales_bias8(const uint8_t* row, int64_t s0, __m256& SL, __m256& SH, __m256& BL,
                                                __m256& BH);

template <>
[[gnu::always_inline]] inline void scales_bias8<12>(const uint8_t* row, int64_t s0, __m256& SL, __m256& SH, __m256& BL,
                                                    __m256& BH) {
    const uint8_t* b = row + (s0 / 8) * 144;
    uint32_t u[4] = {};
    std::memcpy(u, b + 4, 12);
    constexpr uint32_t k1 = 0x3f3f3f3f, k2 = 0x0f0f0f0f, k3 = 0x03030303;
    u[3] = ((u[2] >> 4) & k2) | (((u[1] >> 6) & k3) << 4);
    const uint32_t aux = u[1] & k1;
    u[1] = (u[2] & k2) | (((u[0] >> 6) & k3) << 4);
    u[2] = aux;
    u[0] &= k1;
    const __m256i sc = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(u)));
    const __m256i mn = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(u + 2)));
    SL = SH = _mm256_mul_ps(_mm256_set1_ps(fp16(b)), _mm256_cvtepi32_ps(sc));
    BL = BH = _mm256_mul_ps(_mm256_set1_ps(-fp16(b + 2)), _mm256_cvtepi32_ps(mn));
}

template <>
[[gnu::always_inline]] inline void scales_bias8<14>(const uint8_t* row, int64_t s0, __m256& SL, __m256& SH, __m256& BL,
                                                    __m256& BH) {
    const uint8_t* b = row + (s0 / 8) * 210;
    const __m128i sc = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 192)),
                                        _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15));
    const __m256 d = _mm256_set1_ps(fp16(b + 208));
    SL = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc)));
    SH = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(sc, 8))));
    BL = _mm256_mul_ps(_mm256_set1_ps(-32.0f), SL);
    BH = _mm256_mul_ps(_mm256_set1_ps(-32.0f), SH);
}

template <>
[[gnu::always_inline]] inline void scales_bias8<19>(const uint8_t* row, int64_t s0, __m256& SL, __m256& SH, __m256& BL,
                                                    __m256& BH) {
    const uint8_t* b = row + (s0 / 8) * 50;
    const __m256i qh = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 34)));
    SL = SH = odd_scale(_mm256_and_si256(_mm256_srli_epi32(qh, 12), _mm256_set1_epi32(7)), fp16(b));
    const __m256i neg = _mm256_slli_epi32(_mm256_srli_epi32(qh, 15), 31);
    const __m256 delta = _mm256_castsi256_ps(_mm256_or_si256(_mm256_castps_si256(_mm256_set1_ps(0.125f)), neg));
    BL = BH = _mm256_mul_ps(SL, delta);
}

template <uint32_t T>
inline constexpr bool kOffsetFormat = T == 12 || T == 14 || T == 19;

template <uint32_t T>
inline constexpr bool kUnsignedFormat = T == 42 || T == 12 || T == 14;

}  // namespace tona::cpu::detail::avx2_dec
