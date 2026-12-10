// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "cpu/experts/experts.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "cpu/detmath.h"
#include "cpu/experts/experts_act.h"
#include "cpu/experts/experts_decode.h"
#include "cpu/experts/experts_decode_vbmi.h"
#include "cpu/experts/experts_internal.h"
#include "cpu/team_pool.h"

namespace tona::cpu::detail::avx512 {

namespace {

using namespace tona::cpu::detail;

// Summation order as row_q8 on the GPU with L = 8 lanes per row (expert groups in the megakernel,
// TONA_MEGA_LANES_EXP): lane j sums the sub-blocks j, j + 8, ... in turn, s = fma(d_x, r, s) with
// r = fma(s_hi, hi, s_lo * lo) (Q2_0 adds fma(-s, sum x_lo, r), fma(-s, sum x_hi, r)), then the xor tree over 4, 2, 1.
// Integer partial sums are exact, so the result is bit-identical to the GPU. Per 8 sub-blocks (4 zmm): vpdpbusd gives
// 16 sums over 4 values per zmm; unpack/add folds four zmm into the sums per 16-value half (lane 4g + k: group g of
// zmm k).
[[gnu::always_inline]] inline __m512i fold4(__m512i a, __m512i b, __m512i c, __m512i d) {
    const __m512i t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));
    const __m512i t2 = _mm512_add_epi32(_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));
    return _mm512_add_epi32(_mm512_unpacklo_epi64(t1, t2), _mm512_unpackhi_epi64(t1, t2));
}

// What the row kernels need besides the weights: x (int8 + metadata, stride xs values), the vectors in mask, and
// the output y (stride ys). subs = row length in 32-value sub-blocks.
struct RowJob {
    const uint8_t* w;
    int64_t row_bytes, subs;
    const int8_t* xq;
    const XMeta* xm;
    int64_t xs;
    uint32_t mask;
    float* y;
    int64_t ys;
    int64_t y_row_off;
};

template <int NB>
struct XGroup {
    __m256 xd[NB];
    __m256 xs0[NB];
    __m256 xs1[NB];
};

// One row's dot-product and scale accumulation for 2 * NCH sub-blocks from s0.
template <uint32_t T, int NB, int NCH>
[[gnu::always_inline]] inline void accum_row_scales(const RowJob& j, int64_t s0, const Dec (&o)[NCH],
                                                    const XGroup<NB>& xg, const __m256 (&sc)[4], __m256 (&acc)[NB]) {
    const __m512i zero = _mm512_setzero_si512();
    // Lane s of the group: lo of sub-block s (even: zmm s/2 group 0, odd: zmm (s-1)/2 group 2), then hi
    const __m512i perm = _mm512_setr_epi32(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
    constexpr __mmask8 lanes = (__mmask8)((1u << (2 * NCH)) - 1);
#pragma GCC unroll 4
    for (int b = 0; b < NB; b++) {
        __m512i dot[4] = {zero, zero, zero, zero};
#pragma GCC unroll 4
        for (int64_t c = 0; c < NCH; c++) {
            const __m512i x = _mm512_loadu_si512(j.xq + b * j.xs + (s0 + 2 * c) * 32);
            dot[c] = _mm512_dpbusd_epi32(zero, o[c].u, _mm512_mask_sub_epi8(x, o[c].neg, zero, x));
        }
        const __m512i lh = _mm512_permutexvar_epi32(perm, fold4(dot[0], dot[1], dot[2], dot[3]));
        const __m256 lo = _mm256_cvtepi32_ps(_mm512_castsi512_si256(lh));
        const __m256 hi = _mm256_cvtepi32_ps(_mm512_extracti32x8_epi32(lh, 1));
        __m256 rr = _mm256_fmadd_ps(sc[1], hi, _mm256_mul_ps(sc[0], lo));
        if constexpr (T == 42) {
            const __m256 nb_ = _mm256_sub_ps(_mm256_setzero_ps(), sc[0]);  // b_lo = b_hi = -s
            rr = _mm256_fmadd_ps(nb_, xg.xs0[b], rr);
            rr = _mm256_fmadd_ps(nb_, xg.xs1[b], rr);
        } else if constexpr (kOffsetFormat<T>) {
            rr = _mm256_fmadd_ps(sc[2], xg.xs0[b], rr);
            rr = _mm256_fmadd_ps(sc[3], xg.xs1[b], rr);
        }
        if constexpr (NCH == 4)
            acc[b] = _mm256_fmadd_ps(xg.xd[b], rr, acc[b]);
        else
            acc[b] = _mm256_mask3_fmadd_ps(xg.xd[b], rr, acc[b], lanes);
    }
}

template <uint32_t T, int NB, int NCH>
[[gnu::always_inline]] inline void accum_row(const RowJob& j, int64_t s0, const uint8_t* row, const Dec (&o)[NCH],
                                             const XGroup<NB>& xg, __m256 (&acc)[NB]) {
    __m256 sc[4];
    if constexpr (kOffsetFormat<T>)
        scales_bias8<T>(row, s0, sc[0], sc[1], sc[2], sc[3]);
    else
        scales8<T>(row, s0, 2 * NCH, sc[0], sc[1]);
    accum_row_scales<T, NB, NCH>(j, s0, o, xg, sc, acc);
}

template <uint32_t T, int R, int NB>
[[gnu::always_inline]] inline void group_step_pair(const RowJob& j, int64_t s0, int64_t r, const XGroup<NB>& xg,
                                                   __m256 (&acc)[R][NB]) {
#pragma GCC unroll 2
    for (int i = 0; i < R; i += 2) {
        const uint8_t* row0 = j.w + (r + i) * j.row_bytes;
        const uint8_t* row1 = j.w + (r + i + 1) * j.row_bytes;
        vbmi::Iq2Pair pair;
        vbmi::decode_pair<T>(row0, row1, s0, pair);
#pragma GCC unroll 2
        for (int k = 0; k < 2; k++) {
            const uint8_t* row = k == 0 ? row0 : row1;
            Dec o[4];
            vbmi::unpack_pair_row<T>(pair, k, row, s0, o);
            if constexpr (T == 16) {
                const __m256 sc[4] = {pair.sl[k], pair.sl[k], _mm256_setzero_ps(), _mm256_setzero_ps()};
                accum_row_scales<T, NB, 4>(j, s0, o, xg, sc, acc[i + k]);
            } else {
                accum_row<T, NB, 4>(j, s0, row, o, xg, acc[i + k]);
            }
        }
    }
}

// One group of 2 * NCH sub-blocks from s0 (NCH = 4 except at the end of a row) for R rows and NB tokens; NCH is
// fixed so the unpacked weights stay in registers
template <uint32_t T, int R, int NB, int NCH>
[[gnu::always_inline]] inline void group_step(const RowJob& j, int64_t s0, int64_t r, __m256 (&acc)[R][NB]) {
    XGroup<NB> xg;
#pragma GCC unroll 4
    for (int b = 0; b < NB; b++) {
        xg.xd[b] = _mm256_loadu_ps(j.xm[b].d + s0);
        if constexpr (T == 42 || kOffsetFormat<T>)
            xg.xs0[b] = _mm256_loadu_ps(j.xm[b].s0 + s0), xg.xs1[b] = _mm256_loadu_ps(j.xm[b].s1 + s0);
    }
    if constexpr (NCH == 4 && vbmi::kHasVbmiPair<T> && R % 2 == 0) {
        group_step_pair<T, R, NB>(j, s0, r, xg, acc);
        return;
    }
#pragma GCC unroll 4
    for (int i = 0; i < R; i++) {
        const uint8_t* row = j.w + (r + i) * j.row_bytes;
        Dec o[NCH];
        if constexpr (NCH == 4 && vbmi::kHasVbmiSingle<T>) {
            vbmi::decode4<T>(row, s0, o);
        } else {
#pragma GCC unroll 4
            for (int64_t c = 0; c < NCH; c++) decode<T>(row, s0 + 2 * c, o[c]);
        }
        accum_row<T, NB, NCH>(j, s0, row, o, xg, acc[i]);
    }
}

// R rows at once (independent chains), x used per 8 sub-blocks for all R rows
template <uint32_t T, int R, int NB>
inline void rows_r(const RowJob& j, int64_t r) {
    __m256 acc[R][NB];
    for (int i = 0; i < R; i++)
        for (int b = 0; b < NB; b++) acc[i][b] = _mm256_setzero_ps();
    int64_t s0 = 0;
    for (; s0 + 8 <= j.subs; s0 += 8) group_step<T, R, NB, 4>(j, s0, r, acc);
    // Only 32/64-element block formats (IQ4_NL, Q2_0) can have non-multiple-of-8 sub-block tails.
    if constexpr (T == 20 || T == 42) {
        switch ((j.subs - s0) / 2) {  // subs is even (row length is a multiple of 64)
            case 1:
                group_step<T, R, NB, 1>(j, s0, r, acc);
                break;
            case 2:
                group_step<T, R, NB, 2>(j, s0, r, acc);
                break;
            case 3:
                group_step<T, R, NB, 3>(j, s0, r, acc);
                break;
            default:
                break;
        }
    }
    for (int i = 0; i < R; i++)
        for (int b = 0; b < NB; b++) {
            if (!(j.mask >> b & 1)) continue;
            // xor tree like __shfl_xor with 4, 2, 1: lane j + lane j ^ off
            const __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc[i][b]), _mm256_extractf128_ps(acc[i][b], 1));
            const __m128 q = _mm_add_ps(h, _mm_movehl_ps(h, h));
            j.y[b * j.ys + (r - j.y_row_off) + i] = _mm_cvtss_f32(_mm_add_ss(q, _mm_shuffle_ps(q, q, 1)));
        }
}

// nb <= 4 vectors: the set bits of mask are collected at the front so only used tokens compute
template <uint32_t T, int NB>
void rows_nb(const RowJob& j, int64_t r0, int64_t r1) {
    int64_t r = r0;
    for (; r + 4 <= r1; r += 4) rows_r<T, 4, NB>(j, r);
    for (; r < r1; r++) rows_r<T, 1, NB>(j, r);
}

// Tokens in groups of up to 4 per pass over the weights; the tokens of mask must be consecutive
template <uint32_t T>
void rows_contiguous(const RowJob& j0, const MatvecJob& a, int n, int first) {
    // Each token computes the same steps whichever group it lands in
    for (int k0 = 0; k0 < n; k0 += 4) {
        RowJob j = j0;
        j.mask = (1u << std::min(4, n - k0)) - 1;
        j.xq = a.xq + first * a.xs + k0 * a.xs;
        j.xm = a.xm + first + k0;
        j.y = a.y + first * a.ys + k0 * a.ys;
        switch (std::min(4, n - k0)) {
            case 1:
                rows_nb<T, 1>(j, a.r0, a.r1);
                break;
            case 2:
                rows_nb<T, 2>(j, a.r0, a.r1);
                break;
            case 3:
                rows_nb<T, 3>(j, a.r0, a.r1);
                break;
            case 4:
                rows_nb<T, 4>(j, a.r0, a.r1);
                break;
            default:
                break;
        }
    }
}

// xm: metadata per token b (build_xmeta); only those with a bit in mask are read
template <uint32_t T>
void rows(const MatvecJob& a) {
    RowJob j{a.w, a.row_bytes, a.in / 32, a.xq, a.xm, a.xs, 1, a.y, a.ys, a.y_row_off};
    // Used tokens one by one: x and y per token through pointers, so gaps in mask cost nothing
    int used[8], n = 0;
    for (int b = 0; b < a.nb; b++)
        if (a.mask >> b & 1) used[n++] = b;
    if (n == 0) return;
    // Consecutive tokens (the common case, 0..n-1) in one pass, otherwise one token at a time
    bool contiguous = true;
    for (int k = 0; k < n; k++) contiguous &= used[k] == used[0] + k;
    if (contiguous) return rows_contiguous<T>(j, a, n, used[0]);
    for (int k = 0; k < n; k++) {
        j.xq = a.xq + used[k] * a.xs, j.xm = a.xm + used[k], j.y = a.y + used[k] * a.ys;
        rows_nb<T, 1>(j, a.r0, a.r1);
    }
}

void matvec_x(const MatvecJob& a) {
    switch (a.type) {
        case 16:
            return rows<16>(a);
        case 17:
            return rows<17>(a);
        case 19:
            return rows<19>(a);
        case 29:
            return rows<29>(a);
        case 22:
            return rows<22>(a);
        case 18:
            return rows<18>(a);
        case 21:
            return rows<21>(a);
        case 23:
            return rows<23>(a);
        case 20:
            return rows<20>(a);
        case 42:
            return rows<42>(a);
        case 12:
            return rows<12>(a);
        case 14:
            return rows<14>(a);
        default:
            break;
    }
    throw std::runtime_error("cpu::matvec_q8: format not supported");
}

// gate and up (an ungated expert has up only): chunk (expert, 16 rows), y per expert [nb][ff]
void stage_gate_up(const FfnCtx& c, Team& team) {
    const FfnArgs& a = c.a;
    const int64_t gchunks = (a.ff + kChunk - 1) / kChunk;
    team.dynamic(c.ne * gchunks, 2, [&](int64_t k) {
        const int e = (int)(k / gchunks);
        const int64_t r0 = (k % gchunks) * kChunk, r1 = std::min(a.ff, r0 + kChunk);
        const ExpertW& X = a.E[e];
        if (X.gate)
            matvec_x({X.t_gate, X.gate, row_bytes_of(X.t_gate, a.d), a.d, r0, r1, a.xq, c.xx, a.d, a.nb, c.mask[e],
                      c.s.g.data() + (size_t)e * a.nb * a.ff, a.ff});
        matvec_x({X.t_up, X.up, row_bytes_of(X.t_up, a.d), a.d, r0, r1, a.xq, c.xx, a.d, a.nb, c.mask[e],
                  c.s.u.data() + (size_t)e * a.nb * a.ff, a.ff});
    });
}

// silu(g) * u (ungated: relu(u)^2) -> int8 per (expert, token)
void stage_activate(const FfnCtx& c, Team& team) {
    const FfnArgs& a = c.a;
    const int64_t ff = a.ff;
    team.blocks((int64_t)c.ne * a.nb, [&](int64_t k) {
        const int e = (int)(k / a.nb), b = (int)(k % a.nb);
        if (!(c.mask[e] >> b & 1)) return;
        float* g = a.E[e].gate ? c.s.g.data() + ((size_t)e * a.nb + b) * ff : nullptr;
        const float* u = c.s.u.data() + ((size_t)e * a.nb + b) * ff;
        int8_t* aq = c.s.aq.data() + ((size_t)e * a.nb + b) * ff;
        Q8Meta* am = c.s.am.data() + ((size_t)e * a.nb + b) * ff / 32;
        if (a.E[e].gate)
            act_quant(g, u, ff, aq, am);
        else
            relu2_quant(u, ff, aq, am);
        build_xmeta(c.s.am.data() + ((size_t)e * a.nb + b) * ff / 32, ff / 32, c.xa[(size_t)e * a.nb + b]);
    });
}

// y[0..n) += to_fix(wgt * t[0..n)); the vector path (n = 16) does the same steps as det::to_fix
void add_weighted_fix(int64_t* y, const float* t, float wgt, int64_t n) {
    if (n != kChunk) {
        for (int64_t r = 0; r < n; r++) y[r] += det::to_fix(wgt * t[r]);
        return;
    }
    const __m512 v = _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(wgt), _mm512_loadu_ps(t)), _mm512_set1_ps(det::kFix));
    const __m512 c = _mm512_roundscale_ps(
        _mm512_min_ps(_mm512_max_ps(v, _mm512_set1_ps(-0x1p62f)), _mm512_set1_ps(0x1p62f)), _MM_FROUND_TO_NEAREST_INT);
    _mm512_storeu_si512(y, _mm512_add_epi64(_mm512_loadu_si512(y), _mm512_cvtps_epi64(_mm512_castps512_ps256(c))));
    _mm512_storeu_si512(y + 8,
                        _mm512_add_epi64(_mm512_loadu_si512(y + 8), _mm512_cvtps_epi64(_mm512_extractf32x8_ps(c, 1))));
}

// down: chunk of 16 rows of y, summed over all experts (no race)
void stage_down(const FfnCtx& c, Team& team) {
    const FfnArgs& a = c.a;
    team.dynamic((a.d + kChunk - 1) / kChunk, 4, [&](int64_t k) {
        const int64_t r0 = k * kChunk, r1 = std::min(a.d, r0 + kChunk);
        float t[8 * kChunk];  // up to 8 tokens per pass
        for (int e = 0; e < c.ne; e++) {
            const ExpertW& X = a.E[e];
            matvec_x({X.t_down, X.down, row_bytes_of(X.t_down, a.ff), a.ff, r0, r1,
                      c.s.aq.data() + (size_t)e * a.nb * a.ff, c.xa + (size_t)e * a.nb, a.ff, a.nb, c.mask[e], t,
                      kChunk, r0});
            for (int b = 0; b < a.nb; b++)
                if (c.mask[e] >> b & 1)
                    add_weighted_fix(c.y + b * a.d + r0, t + b * kChunk, a.w[b * c.ne + e], r1 - r0);
        }
    });
}

}  // namespace

void matvec_q8(const MatvecArgs& a) {
    if (a.nb > 8) throw std::runtime_error("cpu::matvec_q8: at most 8 vectors");
    if (a.in % 64) throw std::runtime_error("cpu::matvec_q8: row length is not a multiple of 64");
    if (a.in / 32 > kMaxSubs) throw std::runtime_error("cpu::matvec_q8: row too long");
    XMeta xmv[8];
    for (int b = 0; b < a.nb; b++)
        if (a.mask >> b & 1) build_xmeta(a.xm + b * a.xs / 32, a.in / 32, xmv[b]);
    matvec_x({a.type, a.w, a.row_bytes, a.in, a.r0, a.r1, a.xq, xmv, a.xs, a.nb, a.mask, a.y, a.ys});
}

void experts_ffn_fix(const FfnArgs& a, int64_t* y, ExpertScratch& s) {
    const int ne = (int)a.E.size();
    std::fill(y, y + a.nb * a.d, 0);
    if (ne == 0) return;
    check_ffn_args(a);
    s.g.resize(a.E[0].gate ? (size_t)ne * a.nb * a.ff : 0), s.u.resize((size_t)ne * a.nb * a.ff);
    s.aq.resize((size_t)ne * a.nb * a.ff), s.am.resize((size_t)ne * a.nb * a.ff / 32);
    s.xa.resize(sizeof(XMeta) * ne * a.nb + 64);
    FfnCtx c(a, s, y);
    for (int b = 0; b < a.nb; b++) build_xmeta(a.xm + b * a.d / 32, a.d / 32, c.xx[b]);
    for (int e = 0; e < ne; e++)
        for (int b = 0; b < a.nb; b++)
            if (a.w[b * ne + e] != 0.0f) c.mask[e] |= 1u << b;
    TeamPool::instance().run(expert_threads(), [&](Team& team) {
        stage_gate_up(c, team);
        stage_activate(c, team);
        stage_down(c, team);
    });
}

}  // namespace tona::cpu::detail::avx512
