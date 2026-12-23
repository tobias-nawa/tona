// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The AVX2 + FMA + F16C tile kernels of the F16 and F32 GEMM (gemm_f16.cpp chooses between these and the scalar ones at
// run time, by CPUID). MSVC compiles this file with /arch:AVX2 (cpu/ops/module.cmake); it defines __AVX2__ but neither
// __FMA__ nor __F16C__, which every AVX2 CPU has, so only GCC and clang ask for those two.
// Everything here has internal linkage and uses no standard library template: code generated for AVX2 must not be
// the copy the linker takes for a function that runs on a CPU without it.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "cpu/ops/gemm_f16_kernels.h"
#include "gguf/quant.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && \
    (defined(_MSC_VER) || (defined(__FMA__) && defined(__F16C__)))
#include <immintrin.h>
#define TONA_GEMM_AVX2_TILES 1
#endif

namespace tona::cpu::ops::detail {

#ifdef TONA_GEMM_AVX2_TILES

namespace {

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

void unpack_f16_row(const uint16_t* src, float* dst, int64_t k) {
    int64_t i = 0;
    for (; i + 7 < k; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
    for (; i < k; ++i) dst[i] = fp16_to_fp32(src[i]);
}

// 3x4 register-blocked AVX2+FMA micro-kernel: loads each W vector once and reuses across 3 rows of A (12 YMM accum).
void dot_mr3_nr4(const float* a_base, const float* w_base, int64_t k, float out_vals[3][4]) {
    const float* a0 = a_base;
    const float* a1 = a_base + k;
    const float* a2 = a_base + 2 * k;
    const float* w0 = w_base;
    const float* w1 = w0 + k;
    const float* w2 = w1 + k;
    const float* w3 = w2 + k;

    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();

    int64_t i = 0;
    for (; i + 7 < k; i += 8) {
        const __m256 va0 = _mm256_loadu_ps(a0 + i);
        const __m256 va1 = _mm256_loadu_ps(a1 + i);
        const __m256 va2 = _mm256_loadu_ps(a2 + i);
        const __m256 vw0 = _mm256_loadu_ps(w0 + i);
        c00 = _mm256_fmadd_ps(va0, vw0, c00);
        c10 = _mm256_fmadd_ps(va1, vw0, c10);
        c20 = _mm256_fmadd_ps(va2, vw0, c20);
        const __m256 vw1 = _mm256_loadu_ps(w1 + i);
        c01 = _mm256_fmadd_ps(va0, vw1, c01);
        c11 = _mm256_fmadd_ps(va1, vw1, c11);
        c21 = _mm256_fmadd_ps(va2, vw1, c21);
        const __m256 vw2 = _mm256_loadu_ps(w2 + i);
        c02 = _mm256_fmadd_ps(va0, vw2, c02);
        c12 = _mm256_fmadd_ps(va1, vw2, c12);
        c22 = _mm256_fmadd_ps(va2, vw2, c22);
        const __m256 vw3 = _mm256_loadu_ps(w3 + i);
        c03 = _mm256_fmadd_ps(va0, vw3, c03);
        c13 = _mm256_fmadd_ps(va1, vw3, c13);
        c23 = _mm256_fmadd_ps(va2, vw3, c23);
    }
    out_vals[0][0] = hsum256_ps(c00);
    out_vals[0][1] = hsum256_ps(c01);
    out_vals[0][2] = hsum256_ps(c02);
    out_vals[0][3] = hsum256_ps(c03);
    out_vals[1][0] = hsum256_ps(c10);
    out_vals[1][1] = hsum256_ps(c11);
    out_vals[1][2] = hsum256_ps(c12);
    out_vals[1][3] = hsum256_ps(c13);
    out_vals[2][0] = hsum256_ps(c20);
    out_vals[2][1] = hsum256_ps(c21);
    out_vals[2][2] = hsum256_ps(c22);
    out_vals[2][3] = hsum256_ps(c23);
    for (; i < k; ++i) {
        const float wv[4] = {w0[i], w1[i], w2[i], w3[i]};
        for (int r = 0; r < 4; ++r) {
            out_vals[0][r] += a0[i] * wv[r];
            out_vals[1][r] += a1[i] * wv[r];
            out_vals[2][r] += a2[i] * wv[r];
        }
    }
}

void dot_mr4_nr4(const float* a_base, const float* w_base, int64_t k, int64_t mr, float out_vals[4][4]) {
    int64_t mi = 0;
    if (mr >= 3) {
        dot_mr3_nr4(a_base, w_base, k, out_vals);
        mi = 3;
    }
    const float* w0 = w_base;
    const float* w1 = w0 + k;
    const float* w2 = w1 + k;
    const float* w3 = w2 + k;
    for (; mi < mr; ++mi) {
        const float* a = a_base + mi * k;
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
        int64_t i = 0;
        for (; i + 7 < k; i += 8) {
            const __m256 va = _mm256_loadu_ps(a + i);
            c0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(w0 + i), c0);
            c1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(w1 + i), c1);
            c2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(w2 + i), c2);
            c3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(w3 + i), c3);
        }
        float s0 = hsum256_ps(c0), s1 = hsum256_ps(c1), s2 = hsum256_ps(c2), s3 = hsum256_ps(c3);
        for (; i < k; ++i) {
            const float av = a[i];
            s0 += av * w0[i];
            s1 += av * w1[i];
            s2 += av * w2[i];
            s3 += av * w3[i];
        }
        out_vals[mi][0] = s0;
        out_vals[mi][1] = s1;
        out_vals[mi][2] = s2;
        out_vals[mi][3] = s3;
    }
}

#include "cpu/ops/gemm_f16_tile_body.h"

void f16_tile(const GemmF16Args& args, int64_t n0, int64_t nr) { run_f16_tile(args, n0, nr); }
void f32_tile(const GemmF32Args& args, int64_t n0, int64_t nr) { run_f32_tile(args, n0, nr); }

}  // namespace

const GemmTiles* gemm_tiles_avx2() {
    static constexpr GemmTiles kTiles{f16_tile, f32_tile};
    return &kTiles;
}

#else

const GemmTiles* gemm_tiles_avx2() { return nullptr; }

#endif

}  // namespace tona::cpu::ops::detail
