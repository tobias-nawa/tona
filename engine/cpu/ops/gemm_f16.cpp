// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "cpu/ops/gemm_f16.h"

#ifdef TONA_CPU_OPS_DOT_AVX512
#include "cpu/ops/gemm_dot_avx512.h"
#endif

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "cpu/team_pool.h"
#include "gguf/quant.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>
#define TONA_AUDIO_F16C 1
#endif

namespace tona::cpu::ops {

namespace {

constexpr int64_t kTileN = 4;

#ifdef TONA_AUDIO_F16C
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
        // fused, spelled out: the result must not depend on the optimization level (the 3-row group rounds once)
        for (int r = 0; r < 4; ++r) {
            out_vals[0][r] = std::fmaf(a0[i], wv[r], out_vals[0][r]);
            out_vals[1][r] = std::fmaf(a1[i], wv[r], out_vals[1][r]);
            out_vals[2][r] = std::fmaf(a2[i], wv[r], out_vals[2][r]);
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
#else
void unpack_f16_row(const uint16_t* src, float* dst, int64_t k) {
    for (int64_t i = 0; i < k; ++i) dst[i] = fp16_to_fp32(src[i]);
}

void dot_mr4_nr4(const float* a_base, const float* w_base, int64_t k, int64_t mr, float out_vals[4][4]) {
    for (int64_t mi = 0; mi < mr; ++mi) {
        const float* a = a_base + mi * k;
        for (int64_t r = 0; r < 4; ++r) {
            const float* wr = w_base + r * k;
            float acc = 0.0f;
            for (int64_t i = 0; i < k; ++i) acc += a[i] * wr[i];
            out_vals[mi][r] = acc;
        }
    }
}
#endif

struct TileOut {
    float* base = nullptr;
    int64_t n_stride = 0;
    const float* bias = nullptr;
    bool accumulate = false;
};

void store_tile_vals(const float vals[4][4], int64_t mr, int64_t nr, const TileOut& dst_info) {
    for (int64_t mi = 0; mi < mr; ++mi) {
        float* dst = dst_info.base + mi * dst_info.n_stride;
        for (int64_t r = 0; r < nr; ++r) {
            if (dst_info.accumulate) {
                dst[r] += vals[mi][r];
            } else {
                dst[r] = dst_info.bias ? (vals[mi][r] + dst_info.bias[r]) : vals[mi][r];
            }
        }
    }
}

void run_f16_tile(const GemmF16Args& args, int64_t n0, int64_t nr) {
    thread_local std::vector<float> w_tile;
    w_tile.assign(static_cast<size_t>(4 * args.k), 0.0f);
    for (int64_t r = 0; r < nr; ++r) {
        unpack_f16_row(args.w + (n0 + r) * args.k, w_tile.data() + r * args.k, args.k);
    }
    const float* bias_tile = args.bias ? (args.bias + n0) : nullptr;
    for (int64_t m0 = 0; m0 < args.m; m0 += 4) {
        const int64_t mr = std::min<int64_t>(4, args.m - m0);
        float vals[4][4] = {};
        dot_mr4_nr4(args.a + m0 * args.k, w_tile.data(), args.k, mr, vals);
        store_tile_vals(vals, mr, nr, TileOut{args.out + m0 * args.n + n0, args.n, bias_tile, args.accumulate});
    }
}

void run_f32_tile(const GemmF32Args& args, int64_t n0, int64_t nr) {
    thread_local std::vector<float> w_pad;
    const float* w_ptr = args.w + n0 * args.k;
    if (nr < 4) {
        w_pad.assign(static_cast<size_t>(4 * args.k), 0.0f);
        std::copy_n(w_ptr, static_cast<size_t>(nr * args.k), w_pad.data());
        w_ptr = w_pad.data();
    }
    const float* bias_tile = args.bias ? (args.bias + n0) : nullptr;
    for (int64_t m0 = 0; m0 < args.m; m0 += 4) {
        const int64_t mr = std::min<int64_t>(4, args.m - m0);
        float vals[4][4] = {};
        dot_mr4_nr4(args.a + m0 * args.k, w_ptr, args.k, mr, vals);
        store_tile_vals(vals, mr, nr, TileOut{args.out + m0 * args.n + n0, args.n, bias_tile, args.accumulate});
    }
}

}  // namespace

#ifdef TONA_CPU_OPS_DOT_AVX512
// Rows enough to reuse a converted weight block; the result of each output is the same as in the loops below
static bool use_blocked(int64_t m) { return m >= 2 * int64_t{6} && detail::dot_avx512_available(); }
#endif

void gemm_f16(const GemmF16Args& args) {
    if (!args.a || !args.w || !args.out) throw std::invalid_argument("gemm_f16: null pointer");
    if (args.m == 0 || args.n == 0) return;
#ifdef TONA_CPU_OPS_DOT_AVX512
    if (use_blocked(args.m)) {
        detail::DotArgs d;
        d.a = args.a;
        d.w16 = args.w;
        d.bias = args.bias;
        d.out = args.out;
        d.m = args.m;
        d.k = args.k;
        d.n = args.n;
        d.n_threads = args.n_threads;
        d.accumulate = args.accumulate;
        detail::gemm_dot_avx512(d);
        return;
    }
#endif
    const int64_t n_tiles = (args.n + kTileN - 1) / kTileN;
    const int64_t work = args.m * args.k * args.n;
    const int nt = (args.n_threads > 1 && work >= 131072 && n_tiles > 1)
                       ? std::min<int>(args.n_threads, static_cast<int>(n_tiles))
                       : 1;
    if (nt <= 1) {
        for (int64_t t = 0; t < n_tiles; ++t) {
            const int64_t n0 = t * kTileN;
            run_f16_tile(args, n0, std::min(kTileN, args.n - n0));
        }
        return;
    }
    tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) {
        team.blocks(n_tiles, [&](int64_t t) {
            const int64_t n0 = t * kTileN;
            run_f16_tile(args, n0, std::min(kTileN, args.n - n0));
        });
    });
}

void gemm_f32(const GemmF32Args& args) {
    if (!args.a || !args.w || !args.out) throw std::invalid_argument("gemm_f32: null pointer");
    if (args.m == 0 || args.n == 0) return;
#ifdef TONA_CPU_OPS_DOT_AVX512
    if (use_blocked(args.m)) {
        detail::DotArgs d;
        d.a = args.a;
        d.w32 = args.w;
        d.bias = args.bias;
        d.out = args.out;
        d.m = args.m;
        d.k = args.k;
        d.n = args.n;
        d.n_threads = args.n_threads;
        d.accumulate = args.accumulate;
        detail::gemm_dot_avx512(d);
        return;
    }
#endif
    const int64_t n_tiles = (args.n + kTileN - 1) / kTileN;
    const int64_t work = args.m * args.k * args.n;
    const int nt = (args.n_threads > 1 && work >= 131072 && n_tiles > 1)
                       ? std::min<int>(args.n_threads, static_cast<int>(n_tiles))
                       : 1;
    if (nt <= 1) {
        for (int64_t t = 0; t < n_tiles; ++t) {
            const int64_t n0 = t * kTileN;
            run_f32_tile(args, n0, std::min(kTileN, args.n - n0));
        }
        return;
    }
    tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) {
        team.blocks(n_tiles, [&](int64_t t) {
            const int64_t n0 = t * kTileN;
            run_f32_tile(args, n0, std::min(kTileN, args.n - n0));
        });
    });
}

}  // namespace tona::cpu::ops
