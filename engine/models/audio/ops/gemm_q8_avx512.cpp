// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// AVX-512 VNNI micro-kernels for Q8_0 x Q8_0 GEMM. Compiled in its own translation unit with
// -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni and dispatched at runtime after CPUID.
#include "models/audio/ops/gemm_q8.h"

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
#include <immintrin.h>

#include <cmath>
#include <cstring>

#include "gguf/quant.h"

namespace tona::models::audio::ops::detail {

namespace {

inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

// Reduces four 512-bit vectors (each holding block b in low 256 bits and block b+1 in high 256 bits)
// into a single 256-bit vector [b_r0, b_r1, b_r2, b_r3, b1_r0, b1_r1, b1_r2, b1_r3].
inline __m256i hsum4_512_epi32(__m512i p0, __m512i p1, __m512i p2, __m512i p3) {
    const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1));
    const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p2, p3), _mm512_unpackhi_epi32(p2, p3));
    const __m512i q = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
    // q has four 128-bit lanes: [L0, L1, H0, H1]; sum L0+L1 into low 128 and H0+H1 into high 128.
    const __m256i even =
        _mm256_inserti128_si256(_mm256_castsi128_si256(_mm512_castsi512_si128(q)), _mm512_extracti32x4_epi32(q, 2), 1);
    const __m256i odd = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm512_extracti32x4_epi32(q, 1)),
                                                _mm512_extracti32x4_epi32(q, 3), 1);
    return _mm256_add_epi32(even, odd);
}

inline __m128i hsum4_256_epi32(__m256i x0, __m256i x1, __m256i x2, __m256i x3) {
    const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(x0, x1), _mm256_unpackhi_epi32(x0, x1));
    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(x2, x3), _mm256_unpackhi_epi32(x2, x3));
    const __m256i q = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
    return _mm_add_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
}

// Fast zero-copy path for M == 1 (LSTM predictor & TDT joint net): streams Q8_0 blocks directly via AVX-512VL VNNI.
void gemm_q8_m1_avx512(const GemmQ8Args& args, const BlockQ8_0* w_blocks, int64_t n0, int64_t nr) {
    const Q8Matrix& a = *args.a;
    const int64_t nb = a.k / kQ8Block;
    const int8_t* qa = a.q.data();
    const float* da = a.d.data();
    float* out = args.out + n0;

    for (int64_t r = 0; r < nr; ++r) {
        const BlockQ8_0* wb = w_blocks + (n0 + r) * nb;
        float acc = 0.0f;
        for (int64_t b = 0; b < nb; ++b) {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qa + b * kQ8Block));
            const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs));
            // Weights can contain -128 in GGUF Q8_0, while activations are clamped to [-127, 127].
            const __m256i uw = _mm256_abs_epi8(vw);
            const __m256i sa = _mm256_sign_epi8(va, vw);
            const __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), uw, sa);
            acc = std::fma(static_cast<float>(hsum256_epi32(p)), da[b] * fp16_to_fp32(wb[b].d), acc);
        }
        if (args.accumulate) {
            out[r] += acc;
        } else {
            out[r] = args.bias ? (acc + args.bias[n0 + r]) : acc;
        }
    }
}

struct UnpackedTile4 {
    int64_t nb = 0;
    std::vector<int8_t> qw;
    std::vector<float> dw4;
    std::vector<int32_t> wb4;
};

void unpack_tile4(const BlockQ8_0* w_blocks, int64_t n0, int64_t nr, int64_t nb, UnpackedTile4& tile) {
    tile.nb = nb;
    tile.qw.resize(static_cast<size_t>(4 * nb * kQ8Block));
    tile.dw4.resize(static_cast<size_t>(nb * 4));
    tile.wb4.resize(static_cast<size_t>(nb * 4));
    const __m256i v128 = _mm256_set1_epi8(static_cast<char>(0x80));
    for (int64_t r = 0; r < nr; ++r) {
        const BlockQ8_0* src = w_blocks + (n0 + r) * nb;
        int8_t* dst_q = tile.qw.data() + static_cast<size_t>(r * nb * kQ8Block);
        for (int64_t b = 0; b < nb; ++b) {
            tile.dw4[static_cast<size_t>(b * 4 + r)] = fp16_to_fp32(src[b].d);
            std::memcpy(dst_q + b * kQ8Block, src[b].qs, kQ8Block);
            const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src[b].qs));
            const __m256i bs = _mm256_dpbusd_epi32(_mm256_setzero_si256(), v128, vw);
            tile.wb4[static_cast<size_t>(b * 4 + r)] = hsum256_epi32(bs);
        }
    }
    for (int64_t r = nr; r < 4; ++r) {
        std::memset(tile.qw.data() + static_cast<size_t>(r * nb * kQ8Block), 0, static_cast<size_t>(nb * kQ8Block));
        for (int64_t b = 0; b < nb; ++b) {
            tile.dw4[static_cast<size_t>(b * 4 + r)] = 0.0f;
            tile.wb4[static_cast<size_t>(b * 4 + r)] = 0;
        }
    }
}

// Accumulates 2 blocks (64 bytes) for one activation row against 4 weight rows using a single 512-bit reduction.
inline void accum_row_pair_4w(__m512i ua, const float* da, const __m512i vw[4], const float* dw4, const int32_t* wb4,
                              __m128& acc) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i p0 = _mm512_dpbusd_epi32(zero, ua, vw[0]);
    const __m512i p1 = _mm512_dpbusd_epi32(zero, ua, vw[1]);
    const __m512i p2 = _mm512_dpbusd_epi32(zero, ua, vw[2]);
    const __m512i p3 = _mm512_dpbusd_epi32(zero, ua, vw[3]);

    const __m256i both =
        _mm256_sub_epi32(hsum4_512_epi32(p0, p1, p2, p3), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb4)));
    const __m256 df = _mm256_cvtepi32_ps(both);
    const __m256 da8 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(da[0])), _mm_set1_ps(da[1]), 1);
    const __m256 sc8 = _mm256_mul_ps(da8, _mm256_loadu_ps(dw4));

    // Sequential block-order FMA preserves bit-exact parity with dot_block_scalar.
    acc = _mm_fmadd_ps(_mm256_castps256_ps128(df), _mm256_castps256_ps128(sc8), acc);
    acc = _mm_fmadd_ps(_mm256_extractf128_ps(df, 1), _mm256_extractf128_ps(sc8, 1), acc);
}

inline void accum_row_one_4w(__m256i ua, float da, const __m256i vw[4], const float* dw4, const int32_t* wb4,
                             __m128& acc) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i p0 = _mm256_dpbusd_epi32(zero, ua, vw[0]);
    const __m256i p1 = _mm256_dpbusd_epi32(zero, ua, vw[1]);
    const __m256i p2 = _mm256_dpbusd_epi32(zero, ua, vw[2]);
    const __m256i p3 = _mm256_dpbusd_epi32(zero, ua, vw[3]);
    const __m128i sum = hsum4_256_epi32(p0, p1, p2, p3);
    const __m128 df = _mm_cvtepi32_ps(_mm_sub_epi32(sum, _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb4))));
    const __m128 sc = _mm_mul_ps(_mm_set1_ps(da), _mm_loadu_ps(dw4));
    acc = _mm_fmadd_ps(df, sc, acc);
}

void store_acc4(__m128 acc, int64_t nr, const float* bias, float* out_row, bool accumulate) {
    alignas(16) float vals[4];
    _mm_store_ps(vals, acc);
    for (int64_t r = 0; r < nr; ++r) {
        if (accumulate) {
            out_row[r] += vals[r];
        } else {
            out_row[r] = bias ? (vals[r] + bias[r]) : vals[r];
        }
    }
}

void run_mr6_block(const Q8Matrix& a, const UnpackedTile4& tile, int64_t m0, int64_t mr, __m128 acc[6]) {
    const int64_t nb = tile.nb;
    const __m512i v128_512 = _mm512_set1_epi8(static_cast<char>(0x80));
    const __m256i v128_256 = _mm256_set1_epi8(static_cast<char>(0x80));
    const int8_t* qw0 = tile.qw.data();
    const int8_t* qw1 = qw0 + nb * kQ8Block;
    const int8_t* qw2 = qw1 + nb * kQ8Block;
    const int8_t* qw3 = qw2 + nb * kQ8Block;

    int64_t b = 0;
    for (; b + 1 < nb; b += 2) {
        const int64_t off = b * kQ8Block;
        const __m512i vw[4] = {_mm512_loadu_si512(qw0 + off), _mm512_loadu_si512(qw1 + off),
                               _mm512_loadu_si512(qw2 + off), _mm512_loadu_si512(qw3 + off)};
        const float* dw = tile.dw4.data() + b * 4;
        const int32_t* wb = tile.wb4.data() + b * 4;
        for (int64_t mi = 0; mi < mr; ++mi) {
            const int8_t* qa = a.q.data() + static_cast<size_t>((m0 + mi) * a.k + off);
            const float* da = a.d.data() + static_cast<size_t>((m0 + mi) * nb + b);
            const __m512i ua = _mm512_xor_si512(_mm512_loadu_si512(qa), v128_512);
            accum_row_pair_4w(ua, da, vw, dw, wb, acc[mi]);
        }
    }
    if (b < nb) {
        const int64_t off = b * kQ8Block;
        const __m256i vw[4] = {
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qw0 + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qw1 + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qw2 + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qw3 + off)),
        };
        const float* dw = tile.dw4.data() + b * 4;
        const int32_t* wb = tile.wb4.data() + b * 4;
        for (int64_t mi = 0; mi < mr; ++mi) {
            const int8_t* qa = a.q.data() + static_cast<size_t>((m0 + mi) * a.k + off);
            const float da = a.d[static_cast<size_t>((m0 + mi) * nb + b)];
            const __m256i ua = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qa)), v128_256);
            accum_row_one_4w(ua, da, vw, dw, wb, acc[mi]);
        }
    }
}

}  // namespace

void gemm_q8_tile_avx512(const GemmQ8Args& args, const BlockQ8_0* w_blocks, int64_t n0, int64_t nr) {
    const Q8Matrix& a = *args.a;
    if (a.rows == 1) {
        gemm_q8_m1_avx512(args, w_blocks, n0, nr);
        return;
    }
    const int64_t n_out = static_cast<int64_t>(args.w->dims[1]);
    const int64_t nb = a.k / kQ8Block;
    thread_local UnpackedTile4 tile;
    unpack_tile4(w_blocks, n0, nr, nb, tile);

    const float* bias_tile = args.bias ? (args.bias + n0) : nullptr;
    for (int64_t m0 = 0; m0 < a.rows; m0 += 6) {
        const int64_t mr = std::min<int64_t>(6, a.rows - m0);
        __m128 acc[6] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(),
                         _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()};
        run_mr6_block(a, tile, m0, mr, acc);
        for (int64_t mi = 0; mi < mr; ++mi) {
            store_acc4(acc[mi], nr, bias_tile, args.out + (m0 + mi) * n_out + n0, args.accumulate);
        }
    }
}

}  // namespace tona::models::audio::ops::detail

#endif
#endif
