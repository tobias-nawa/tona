// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Internal AVX2/portable SIMD helpers for Nemotron-3-Diarization CPU execution.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "cpu/ops/gemm_q8.h"
#include "cpu/team_pool.h"
#include "gguf/quant.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define TONA_DIAR_AVX2 1
#endif

namespace tona::models::audio::nemotron_diar::detail {

inline float sigmoid_f32(float x) { return 1.0f / (1.0f + std::exp(-x)); }

#ifdef TONA_DIAR_AVX2
// Fast AVX2 exp(x) via Cody-Waite range reduction and degree-5 minimax polynomial (max error < 2 ULP on [-87, 88]).
inline __m256 exp_f32_avx2(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.33654475f);
    const __m256 hi = _mm256_set1_ps(88.72283905f);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, x));
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    const __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(ki));
}

// Vectorized Abramowitz & Stegun 7.1.26 erf(x) + GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2))), max err < 1.5e-7.
inline __m256 gelu_erf_avx2(__m256 x) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 z = _mm256_mul_ps(x, _mm256_set1_ps(0.7071067811865475244f));
    const __m256 az = _mm256_andnot_ps(sign_mask, z);
    const __m256 sign = _mm256_and_ps(sign_mask, z);
    const __m256 t =
        _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_fmadd_ps(_mm256_set1_ps(0.3275911f), az, _mm256_set1_ps(1.0f)));
    __m256 poly = _mm256_set1_ps(1.061405429f);
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-1.453152027f));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(1.421413741f));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-0.284496736f));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(0.254829592f));
    const __m256 e = exp_f32_avx2(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(az, az)));
    const __m256 erf_abs = _mm256_fnmadd_ps(_mm256_mul_ps(poly, t), e, _mm256_set1_ps(1.0f));
    const __m256 erf_v = _mm256_or_ps(erf_abs, sign);
    return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x), _mm256_add_ps(_mm256_set1_ps(1.0f), erf_v));
}

inline float hmax256_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

inline float hsum256_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline void quantize_row_fast(const float* src, int64_t k, int8_t* dst_q, float* dst_d) {
    const int64_t nb = k / cpu::ops::kQ8Block;
    const __m256 abs_mask = _mm256_set1_ps(-0.0f);
    const __m256 v_lo = _mm256_set1_ps(-127.0f);
    const __m256 v_hi = _mm256_set1_ps(127.0f);
    for (int64_t b = 0; b < nb; ++b) {
        const float* v = src + b * cpu::ops::kQ8Block;
        const __m256 f0 = _mm256_loadu_ps(v);
        const __m256 f1 = _mm256_loadu_ps(v + 8);
        const __m256 f2 = _mm256_loadu_ps(v + 16);
        const __m256 f3 = _mm256_loadu_ps(v + 24);
        const __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(abs_mask, f0), _mm256_andnot_ps(abs_mask, f1));
        const __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(abs_mask, f2), _mm256_andnot_ps(abs_mask, f3));
        const float amax = hmax256_ps(_mm256_max_ps(m01, m23));
        bool all_finite = std::isfinite(amax);
        if (all_finite) {
            for (int j = 0; j < cpu::ops::kQ8Block; ++j) {
                if (!std::isfinite(v[j])) {
                    all_finite = false;
                    break;
                }
            }
        }
        const float d = all_finite ? (amax / 127.0f) : 0.0f;
        const float id = (d > 0.0f && std::isfinite(d)) ? (1.0f / d) : 0.0f;
        if (!all_finite || !(d > 0.0f) || !std::isfinite(id)) {
            dst_d[b] = 0.0f;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + b * cpu::ops::kQ8Block), _mm256_setzero_si256());
            continue;
        }
        dst_d[b] = fp16_to_fp32(fp32_to_fp16(d));
        const __m256 vid = _mm256_set1_ps(id);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f0, vid), v_lo), v_hi));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f1, vid), v_lo), v_hi));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f2, vid), v_lo), v_hi));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f3, vid), v_lo), v_hi));
        const __m256i p01 = _mm256_packs_epi32(i0, i1);
        const __m256i p23 = _mm256_packs_epi32(i2, i3);
        const __m256i p0123 = _mm256_packs_epi16(p01, p23);
        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + b * cpu::ops::kQ8Block),
                            _mm256_permutevar8x32_epi32(p0123, perm));
    }
}

// 4x16 register-blocked AVX2+FMA P[t, t] @ V[t, d] -> out_h[t, d] with zero horizontal reductions.
inline void pv_matmul_avx2(const float* p, const float* vh, float* out, int t, int d, int out_stride) {
    int i = 0;
    for (; i + 3 < t; i += 4) {
        const float* p0 = p + static_cast<size_t>(i) * t;
        const float* p1 = p0 + t;
        const float* p2 = p1 + t;
        const float* p3 = p2 + t;
        for (int c = 0; c + 15 < d; c += 16) {
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
            __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
            for (int j = 0; j < t; ++j) {
                const float* vj = vh + static_cast<size_t>(j) * d + c;
                const __m256 v0 = _mm256_loadu_ps(vj);
                const __m256 v1 = _mm256_loadu_ps(vj + 8);
                const __m256 w0 = _mm256_broadcast_ss(p0 + j);
                a00 = _mm256_fmadd_ps(w0, v0, a00);
                a01 = _mm256_fmadd_ps(w0, v1, a01);
                const __m256 w1 = _mm256_broadcast_ss(p1 + j);
                a10 = _mm256_fmadd_ps(w1, v0, a10);
                a11 = _mm256_fmadd_ps(w1, v1, a11);
                const __m256 w2 = _mm256_broadcast_ss(p2 + j);
                a20 = _mm256_fmadd_ps(w2, v0, a20);
                a21 = _mm256_fmadd_ps(w2, v1, a21);
                const __m256 w3 = _mm256_broadcast_ss(p3 + j);
                a30 = _mm256_fmadd_ps(w3, v0, a30);
                a31 = _mm256_fmadd_ps(w3, v1, a31);
            }
            _mm256_storeu_ps(out + static_cast<size_t>(i) * out_stride + c, a00);
            _mm256_storeu_ps(out + static_cast<size_t>(i) * out_stride + c + 8, a01);
            _mm256_storeu_ps(out + static_cast<size_t>(i + 1) * out_stride + c, a10);
            _mm256_storeu_ps(out + static_cast<size_t>(i + 1) * out_stride + c + 8, a11);
            _mm256_storeu_ps(out + static_cast<size_t>(i + 2) * out_stride + c, a20);
            _mm256_storeu_ps(out + static_cast<size_t>(i + 2) * out_stride + c + 8, a21);
            _mm256_storeu_ps(out + static_cast<size_t>(i + 3) * out_stride + c, a30);
            _mm256_storeu_ps(out + static_cast<size_t>(i + 3) * out_stride + c + 8, a31);
        }
    }
    for (; i < t; ++i) {
        float* oi = out + static_cast<size_t>(i) * out_stride;
        std::fill_n(oi, d, 0.0f);
        const float* pi = p + static_cast<size_t>(i) * t;
        for (int j = 0; j < t; ++j) {
            const float w = pi[j];
            const float* vj = vh + static_cast<size_t>(j) * d;
            for (int c = 0; c < d; ++c) oi[c] += w * vj[c];
        }
    }
}
#endif

inline void quantize_f32_to_q8_fast(const float* x, int64_t rows, int64_t k, cpu::ops::Q8Matrix& out, int n_threads) {
#ifdef TONA_DIAR_AVX2
    out.resize(rows, k);
    const int64_t nb = k / cpu::ops::kQ8Block;
    auto run_r = [&](int64_t r) {
        quantize_row_fast(x + static_cast<size_t>(r * k), k, out.q.data() + static_cast<size_t>(r * k),
                          out.d.data() + static_cast<size_t>(r * nb));
    };
    const int nt = (n_threads > 1 && rows >= 8) ? std::min<int>(n_threads, static_cast<int>(rows)) : 1;
    if (nt <= 1) {
        for (int64_t r = 0; r < rows; ++r) run_r(r);
        return;
    }
    tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) { team.blocks(rows, run_r); });
#else
    cpu::ops::quantize_f32_to_q8(x, rows, k, out, n_threads);
#endif
}

struct LayerNormArgs {
    const float* in = nullptr;
    const float* weight = nullptr;
    const float* bias = nullptr;
    float* out = nullptr;
    int rows = 0;
    int d = 0;
    float eps = 1e-5f;
    int n_threads = 1;
};

inline void layer_norm_row(const LayerNormArgs& a, int r) {
    const float* x = a.in + static_cast<size_t>(r) * a.d;
    float* y = a.out + static_cast<size_t>(r) * a.d;
    const float inv_d = 1.0f / static_cast<float>(a.d);
    float sum = 0.0f;
    int i = 0;
#ifdef TONA_DIAR_AVX2
    __m256 vsum = _mm256_setzero_ps();
    for (; i + 7 < a.d; i += 8) vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(x + i));
    sum = hsum256_ps(vsum);
#endif
    for (; i < a.d; ++i) sum += x[i];
    const float mean_f = sum * inv_d;

    float var = 0.0f;
    i = 0;
#ifdef TONA_DIAR_AVX2
    const __m256 vmean = _mm256_set1_ps(mean_f);
    __m256 vvar = _mm256_setzero_ps();
    for (; i + 7 < a.d; i += 8) {
        const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmean);
        vvar = _mm256_fmadd_ps(diff, diff, vvar);
    }
    var = hsum256_ps(vvar);
#endif
    for (; i < a.d; ++i) {
        const float diff = x[i] - mean_f;
        var += diff * diff;
    }
    const float inv_std = 1.0f / std::sqrt(var * inv_d + a.eps);

    i = 0;
#ifdef TONA_DIAR_AVX2
    if (a.weight && a.bias) {
        const __m256 vis = _mm256_set1_ps(inv_std);
        for (; i + 7 < a.d; i += 8) {
            const __m256 norm = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmean), vis);
            _mm256_storeu_ps(y + i, _mm256_fmadd_ps(norm, _mm256_loadu_ps(a.weight + i), _mm256_loadu_ps(a.bias + i)));
        }
    }
#endif
    for (; i < a.d; ++i) {
        float v = (x[i] - mean_f) * inv_std;
        if (a.weight) v *= a.weight[i];
        if (a.bias) v += a.bias[i];
        y[i] = v;
    }
}

inline void layer_norm_parallel(const LayerNormArgs& a) {
    if (a.rows <= 0 || a.d <= 0) return;
    const int nt = (a.n_threads > 1 && a.rows >= 16) ? std::min(a.n_threads, a.rows) : 1;
    if (nt <= 1) {
        for (int r = 0; r < a.rows; ++r) layer_norm_row(a, r);
        return;
    }
    tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) {
        team.blocks(a.rows, [&](int64_t r) { layer_norm_row(a, static_cast<int>(r)); });
    });
}

inline void gelu_erf_range(float* x, size_t lo, size_t hi) {
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    size_t i = lo;
#ifdef TONA_DIAR_AVX2
    for (; i + 7 < hi; i += 8) {
        _mm256_storeu_ps(x + i, gelu_erf_avx2(_mm256_loadu_ps(x + i)));
    }
#endif
    for (; i < hi; ++i) {
        x[i] = 0.5f * x[i] * (1.0f + std::erff(x[i] * kInvSqrt2));
    }
}

inline void gelu_erf_parallel(float* x, size_t n, int n_threads) {
    const int64_t chunks = static_cast<int64_t>((n + 4095) / 4096);
    const int nt = (n_threads > 1 && chunks > 1) ? std::min<int>(n_threads, static_cast<int>(chunks)) : 1;
    if (nt <= 1) {
        gelu_erf_range(x, 0, n);
        return;
    }
    tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) {
        team.blocks(chunks, [&](int64_t c) {
            const size_t lo = static_cast<size_t>(c) * 4096;
            gelu_erf_range(x, lo, std::min(n, lo + 4096));
        });
    });
}

inline void softmax_row_inplace(float* row, int n) {
    float max_v = -std::numeric_limits<float>::infinity();
    int j = 0;
#ifdef TONA_DIAR_AVX2
    __m256 vmax = _mm256_set1_ps(max_v);
    for (; j + 7 < n; j += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(row + j));
    max_v = hmax256_ps(vmax);
#endif
    for (; j < n; ++j) max_v = std::max(max_v, row[j]);

    float sum = 0.0f;
    j = 0;
#ifdef TONA_DIAR_AVX2
    const __m256 vm = _mm256_set1_ps(max_v);
    __m256 vsum = _mm256_setzero_ps();
    for (; j + 7 < n; j += 8) {
        const __m256 e = exp_f32_avx2(_mm256_sub_ps(_mm256_loadu_ps(row + j), vm));
        _mm256_storeu_ps(row + j, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    sum = hsum256_ps(vsum);
#endif
    for (; j < n; ++j) {
        const float e = std::exp(row[j] - max_v);
        row[j] = e;
        sum += e;
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    j = 0;
#ifdef TONA_DIAR_AVX2
    const __m256 vinv = _mm256_set1_ps(inv);
    for (; j + 7 < n; j += 8) _mm256_storeu_ps(row + j, _mm256_mul_ps(_mm256_loadu_ps(row + j), vinv));
#endif
    for (; j < n; ++j) row[j] *= inv;
}

inline void pv_matmul_scalar(const float* p, const float* vh, float* out, int t, int d, int out_stride) {
    for (int i = 0; i < t; ++i) {
        float* oi = out + static_cast<size_t>(i) * out_stride;
        std::fill_n(oi, d, 0.0f);
        const float* pi = p + static_cast<size_t>(i) * t;
        for (int j = 0; j < t; ++j) {
            const float w = pi[j];
            const float* vj = vh + static_cast<size_t>(j) * d;
            for (int c = 0; c < d; ++c) oi[c] += w * vj[c];
        }
    }
}

}  // namespace tona::models::audio::nemotron_diar::detail
