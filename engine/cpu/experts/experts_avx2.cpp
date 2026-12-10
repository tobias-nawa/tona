// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// AVX2+FMA+BMI2+F16C (x86-64-v3) fallback for CPU experts on CPUs without AVX-512 VNNI+VBMI (e.g. Zen 2/3,
// Intel 12th-15th gen). Uses the exact same 8-lane summation order and detmath steps so outputs are bit-identical
// to the AVX-512 path and the GPU megakernel.
#include <immintrin.h>

#include <algorithm>
#include <stdexcept>

#include "cpu/detmath.h"
#include "cpu/experts/experts.h"
#include "cpu/experts/experts_decode_avx2.h"
#include "cpu/experts/experts_internal.h"
#include "cpu/team_pool.h"

namespace tona::cpu::detail::avx2 {

namespace {

using namespace tona::cpu::detail;
using namespace tona::cpu::detail::avx2_dec;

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

// Expand 32 sign bits to 32 bytes: 0xff where bit is 1, 0x00 where bit is 0
TONA_ALWAYS_INLINE __m256i mask32_bytes(uint32_t m) {
    const __m256i v = _mm256_set1_epi32(static_cast<int>(m));
    const __m256i shuf = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3,
                                          3, 3, 3, 3, 3, 3);
    const __m256i bit = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    return _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(v, shuf), bit), bit);
}

// Dot product of one 32-value sub-block: lower 128b holds 4 int32 partial sums of lo half, upper 128b of hi half.
// Magnitudes u are <= 127 and x is in [-127, 127], so maddubs_epi16 (max 2 * 127 * 127 = 32258) never saturates.
template <bool Unsigned>
TONA_ALWAYS_INLINE __m256i dot_sub32(__m256i u, uint32_t neg, const int8_t* xp) {
    __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp));
    if constexpr (!Unsigned) {
        const __m256i m = mask32_bytes(neg);
        x = _mm256_sub_epi8(_mm256_xor_si256(x, m), m);
    }
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, x), _mm256_set1_epi16(1));
}

// Fold 4 sub-block dot vectors into one __m256i: lower 128b = [lo0..lo3], upper 128b = [hi0..hi3]
TONA_ALWAYS_INLINE __m256i fold4_256(__m256i a, __m256i b, __m256i c, __m256i d) {
    const __m256i t1 = _mm256_add_epi32(_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
    const __m256i t2 = _mm256_add_epi32(_mm256_unpacklo_epi32(c, d), _mm256_unpackhi_epi32(c, d));
    return _mm256_add_epi32(_mm256_unpacklo_epi64(t1, t2), _mm256_unpackhi_epi64(t1, t2));
}

template <int NCH>
TONA_ALWAYS_INLINE __m256 tail_mask() {
    constexpr int n = 2 * NCH;
    return _mm256_castsi256_ps(_mm256_setr_epi32(n > 0 ? -1 : 0, n > 1 ? -1 : 0, n > 2 ? -1 : 0, n > 3 ? -1 : 0,
                                                 n > 4 ? -1 : 0, n > 5 ? -1 : 0, n > 6 ? -1 : 0, n > 7 ? -1 : 0));
}

template <uint32_t T, int R, int NB, int NCH>
TONA_ALWAYS_INLINE void group_step(const RowJob& j, int64_t s0, int64_t r, __m256 (&acc)[R][NB]) {
    const __m256i zero = _mm256_setzero_si256();
    __m256 xd[NB], xs0[NB], xs1[NB];
    for (int b = 0; b < NB; b++) {
        xd[b] = _mm256_loadu_ps(j.xm[b].d + s0);
        if constexpr (T == 42 || kOffsetFormat<T>)
            xs0[b] = _mm256_loadu_ps(j.xm[b].s0 + s0), xs1[b] = _mm256_loadu_ps(j.xm[b].s1 + s0);
    }
    for (int i = 0; i < R; i++) {
        const uint8_t* row = j.w + (r + i) * j.row_bytes;
        Dec256 o[NCH];
        for (int64_t c = 0; c < NCH; c++) decode<T>(row, s0 + 2 * c, o[c]);
        __m256 SL, SH, BL, BH;
        if constexpr (kOffsetFormat<T>)
            scales_bias8<T>(row, s0, SL, SH, BL, BH);
        else
            scales8<T>(row, s0, 2 * NCH, SL, SH);
        for (int b = 0; b < NB; b++) {
            __m256i d[8] = {zero, zero, zero, zero, zero, zero, zero, zero};
            for (int64_t c = 0; c < NCH; c++) {
                const int8_t* xp = j.xq + b * j.xs + (s0 + 2 * c) * 32;
                d[2 * c] = dot_sub32<kUnsignedFormat<T>>(o[c].u0, o[c].neg0, xp);
                d[2 * c + 1] = dot_sub32<kUnsignedFormat<T>>(o[c].u1, o[c].neg1, xp + 32);
            }
            const __m256i f0 = fold4_256(d[0], d[1], d[2], d[3]);
            const __m256i f1 = fold4_256(d[4], d[5], d[6], d[7]);
            const __m256 lo = _mm256_cvtepi32_ps(_mm256_permute2x128_si256(f0, f1, 0x20));
            const __m256 hi = _mm256_cvtepi32_ps(_mm256_permute2x128_si256(f0, f1, 0x31));
            __m256 rr = _mm256_fmadd_ps(SH, hi, _mm256_mul_ps(SL, lo));
            if constexpr (T == 42) {
                const __m256 nb_ = _mm256_sub_ps(_mm256_setzero_ps(), SL);
                rr = _mm256_fmadd_ps(nb_, xs0[b], rr);
                rr = _mm256_fmadd_ps(nb_, xs1[b], rr);
            } else if constexpr (kOffsetFormat<T>) {
                rr = _mm256_fmadd_ps(BL, xs0[b], rr);
                rr = _mm256_fmadd_ps(BH, xs1[b], rr);
            }
            const __m256 next = _mm256_fmadd_ps(xd[b], rr, acc[i][b]);
            if constexpr (NCH == 4)
                acc[i][b] = next;
            else
                acc[i][b] = _mm256_blendv_ps(acc[i][b], next, tail_mask<NCH>());
        }
    }
}

template <uint32_t T, int R, int NB>
inline void rows_r(const RowJob& j, int64_t r) {
    __m256 acc[R][NB];
    for (int i = 0; i < R; i++)
        for (int b = 0; b < NB; b++) acc[i][b] = _mm256_setzero_ps();
    int64_t s0 = 0;
    for (; s0 + 8 <= j.subs; s0 += 8) group_step<T, R, NB, 4>(j, s0, r, acc);
    switch ((j.subs - s0) / 2) {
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
    for (int i = 0; i < R; i++)
        for (int b = 0; b < NB; b++) {
            if (!(j.mask >> b & 1)) continue;
            const __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc[i][b]), _mm256_extractf128_ps(acc[i][b], 1));
            const __m128 q = _mm_add_ps(h, _mm_movehl_ps(h, h));
            j.y[b * j.ys + (r - j.y_row_off) + i] = _mm_cvtss_f32(_mm_add_ss(q, _mm_shuffle_ps(q, q, 1)));
        }
}

template <uint32_t T, int NB>
void rows_nb(const RowJob& j, int64_t r0, int64_t r1) {
    int64_t r = r0;
    for (; r + 4 <= r1; r += 4) rows_r<T, 4, NB>(j, r);
    for (; r < r1; r++) rows_r<T, 1, NB>(j, r);
}

template <uint32_t T>
void rows_contiguous(const RowJob& j0, const MatvecJob& a, int n, int first) {
    for (int k0 = 0; k0 < n; k0 += 4) {
        RowJob j = j0;
        j.mask = (1u << std::min(4, n - k0)) - 1;
        j.xq = a.xq + (first + k0) * a.xs;
        j.xm = a.xm + first + k0;
        j.y = a.y + (first + k0) * a.ys;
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

template <uint32_t T>
void rows(const MatvecJob& a) {
    RowJob j{a.w, a.row_bytes, a.in / 32, a.xq, a.xm, a.xs, 1, a.y, a.ys, a.y_row_off};
    int used[8], n = 0;
    for (int b = 0; b < a.nb; b++)
        if (a.mask >> b & 1) used[n++] = b;
    if (n == 0) return;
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

void stage_gate_up(const FfnCtx& c, Team& team) {
    const FfnArgs& a = c.a;
    const int64_t gchunks = (a.ff + kChunk - 1) / kChunk;
    team.dynamic(c.ne * gchunks, 2, [&](int64_t k) {
        const int e = static_cast<int>(k / gchunks);
        const int64_t r0 = (k % gchunks) * kChunk, r1 = std::min(a.ff, r0 + kChunk);
        const ExpertW& X = a.E[e];
        if (X.gate)
            matvec_x({X.t_gate, X.gate, row_bytes_of(X.t_gate, a.d), a.d, r0, r1, a.xq, c.xx, a.d, a.nb, c.mask[e],
                      c.s.g.data() + static_cast<size_t>(e) * a.nb * a.ff, a.ff});
        matvec_x({X.t_up, X.up, row_bytes_of(X.t_up, a.d), a.d, r0, r1, a.xq, c.xx, a.d, a.nb, c.mask[e],
                  c.s.u.data() + static_cast<size_t>(e) * a.nb * a.ff, a.ff});
    });
}

void stage_activate(const FfnCtx& c, Team& team) {
    const FfnArgs& a = c.a;
    const int64_t ff = a.ff;
    team.blocks(static_cast<int64_t>(c.ne) * a.nb, [&](int64_t k) {
        const int e = static_cast<int>(k / a.nb), b = static_cast<int>(k % a.nb);
        if (!(c.mask[e] >> b & 1)) return;
        float* g = a.E[e].gate ? c.s.g.data() + (static_cast<size_t>(e) * a.nb + b) * ff : nullptr;
        float* u = c.s.u.data() + (static_cast<size_t>(e) * a.nb + b) * ff;
        int8_t* aq = c.s.aq.data() + (static_cast<size_t>(e) * a.nb + b) * ff;
        Q8Meta* am = c.s.am.data() + (static_cast<size_t>(e) * a.nb + b) * ff / 32;
        if (g) {
            for (int64_t i = 0; i < ff; i++) g[i] = det::silu(g[i]) * u[i];
            quantize_q8(g, ff, aq, am);
        } else {
            for (int64_t i = 0; i < ff; i++) u[i] = u[i] > 0.0f ? u[i] * u[i] : 0.0f;
            quantize_q8(u, ff, aq, am);
        }
        build_xmeta(am, ff / 32, c.xa[static_cast<size_t>(e) * a.nb + b]);
    });
}

void stage_down(const FfnCtx& c, Team& team) {
    const FfnArgs& a = c.a;
    team.dynamic((a.d + kChunk - 1) / kChunk, 4, [&](int64_t k) {
        const int64_t r0 = k * kChunk, r1 = std::min(a.d, r0 + kChunk);
        float t[8 * kChunk];
        for (int e = 0; e < c.ne; e++) {
            const ExpertW& X = a.E[e];
            matvec_x({X.t_down, X.down, row_bytes_of(X.t_down, a.ff), a.ff, r0, r1,
                      c.s.aq.data() + static_cast<size_t>(e) * a.nb * a.ff, c.xa + static_cast<size_t>(e) * a.nb, a.ff,
                      a.nb, c.mask[e], t, kChunk, r0});
            for (int b = 0; b < a.nb; b++) {
                if (!(c.mask[e] >> b & 1)) continue;
                int64_t* dst = c.y + b * a.d + r0;
                const float wgt = a.w[b * c.ne + e];
                for (int64_t r = 0; r < r1 - r0; r++) dst[r] += det::to_fix(wgt * t[b * kChunk + r]);
            }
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
    const int ne = static_cast<int>(a.E.size());
    std::fill(y, y + a.nb * a.d, 0);
    if (ne == 0) return;
    check_ffn_args(a);
    s.g.resize(a.E[0].gate ? static_cast<size_t>(ne) * a.nb * a.ff : 0),
        s.u.resize(static_cast<size_t>(ne) * a.nb * a.ff);
    s.aq.resize(static_cast<size_t>(ne) * a.nb * a.ff), s.am.resize(static_cast<size_t>(ne) * a.nb * a.ff / 32);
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

}  // namespace tona::cpu::detail::avx2
