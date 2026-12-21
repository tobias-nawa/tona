// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <immintrin.h>

#include <cmath>
#include <cstring>

#include "cpu/ops/exp_f32.h"
#include "cpu/ops/gemm_dot_avx512.h"

namespace tona::cpu::ops {

namespace {

// glibc sysdeps/ieee754/flt-32/e_exp2f_data.c (table of 2^(i/32) minus (i << 47) as bit patterns) and the constants
// of e_expf.c, all as IEEE doubles: x * 32 / ln 2, the polynomial coefficients scaled by powers of 32, 1.5 * 2^52.
constexpr uint64_t kTable[32] = {0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
                                 0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
                                 0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
                                 0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
                                 0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
                                 0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
                                 0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
                                 0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540};
constexpr uint64_t kInvLn2N = 0x40471547652b82fe, kC0 = 0x3ebc6af84b912394, kC1 = 0x3f2ebfce50fac4f3,
                   kC2 = 0x3f962e42ff0c52d6, kShift = 0x4338000000000000;

inline __m512d dconst(uint64_t bits) { return _mm512_castsi512_pd(_mm512_set1_epi64(static_cast<int64_t>(bits))); }

// Eight lanes, the operation order of __expf_fma
inline __m256 exp8(__m256 x) {
    const __m512d xd = _mm512_cvtps_pd(x);
    const __m512d shift = dconst(kShift), inv = dconst(kInvLn2N);
    __m512d kd = _mm512_fmadd_pd(inv, xd, shift);
    const __m512i ki = _mm512_castpd_si512(kd);
    kd = _mm512_sub_pd(kd, shift);
    const __m512d r = _mm512_fmsub_pd(inv, xd, kd);
    const __m512i idx = _mm512_and_si512(ki, _mm512_set1_epi64(31));
    const __m512i t = _mm512_add_epi64(_mm512_i64gather_epi64(idx, kTable, 8), _mm512_slli_epi64(ki, 47));
    const __m512d z = _mm512_fmadd_pd(r, dconst(kC0), dconst(kC1));
    const __m512d r2 = _mm512_mul_pd(r, r);
    __m512d y = _mm512_fmadd_pd(r, dconst(kC2), _mm512_set1_pd(1.0));
    y = _mm512_fmadd_pd(z, r2, y);
    return _mm512_cvtpd_ps(_mm512_mul_pd(y, _mm512_castsi512_pd(t)));
}

// The lanes the fast path of glibc covers: |x| < 88 (the exponent test of the library)
inline __mmask8 in_range(__m256 x) {
    return _mm256_cmp_ps_mask(_mm256_and_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff))),
                              _mm256_set1_ps(88.0f), _CMP_LT_OQ);
}

void exp8_checked(const float* in, float* out) {
    const __m256 x = _mm256_loadu_ps(in);
    const __mmask8 ok = in_range(x);
    float orig[8];
    _mm256_storeu_ps(orig, x);  // `out` may be `in`
    _mm256_storeu_ps(out, exp8(x));
    if (ok != 0xff) {
        for (int i = 0; i < 8; ++i) {
            if (!((ok >> i) & 1)) out[i] = std::exp(orig[i]);
        }
    }
}

}  // namespace

namespace detail {

void exp_avx512(float* x, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) exp8_checked(x + i, x + i);
    if (i < n) {
        float in[8] = {}, out[8];
        std::memcpy(in, x + i, static_cast<size_t>(n - i) * sizeof(float));
        exp8_checked(in, out);
        std::memcpy(x + i, out, static_cast<size_t>(n - i) * sizeof(float));
    }
}

}  // namespace detail

}  // namespace tona::cpu::ops
