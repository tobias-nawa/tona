// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "cpu/ops/gemm_dot_avx512.h"

#include <immintrin.h>
#if defined(__linux__)
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <vector>

#include "cpu/team_pool.h"

namespace tona::cpu::ops::detail {

namespace {

constexpr int64_t kMr = 6;     // rows per micro tile: 24 accumulators of 32 registers, 10 loads per 24 FMA
constexpr int64_t kPanel = 8;  // columns per packed panel: four zmm of two columns each
constexpr int64_t kStep = 8;   // k per fused multiply-add of one partial-sum lane group

// L2 of one core: the blocks are sized from it so that a packed weight block and a block of rows stay resident.
// Zen 5 has 1 MiB per core; 512 KiB is the fallback when the OS does not say.
int64_t l1_bytes() {
    static const int64_t bytes = [] {
#if defined(__linux__) && defined(_SC_LEVEL1_DCACHE_SIZE)
        const long v = sysconf(_SC_LEVEL1_DCACHE_SIZE);
        if (v > 0) return static_cast<int64_t>(v);
#endif
        return int64_t{32} * 1024;
    }();
    return bytes;
}

int64_t l2_bytes() {
    static const int64_t bytes = [] {
#if defined(__linux__) && defined(_SC_LEVEL2_CACHE_SIZE)
        const long v = sysconf(_SC_LEVEL2_CACHE_SIZE);
        if (v > 0) return static_cast<int64_t>(v);
#endif
        return int64_t{512} * 1024;
    }();
    return bytes;
}

inline float hsum8(const float* p) {
    const __m256 v = _mm256_loadu_ps(p);
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

struct Plan {
    int64_t k8 = 0, kt = 0;      // full steps (in elements) and tail length
    int64_t panels = 1;          // panels per task
    int64_t rows_per_sub = kMr;  // rows that share one pass over the weight block
    int64_t rows_per_task = kMr;
    int64_t n_blocks = 1, m_chunks = 1;
    int64_t chunk_steps = 1;  // k steps per pass over a row group: the weight chunk and the row chunks stay in L1
};

Plan make_plan(const DotArgs& a) {
    Plan p;
    p.k8 = a.k - a.k % kStep;
    p.kt = a.k % kStep;
    const int64_t l2 = l2_bytes();
    const int64_t panel_bytes = static_cast<int64_t>(kPanel) * a.k * 4;
    p.panels = std::clamp<int64_t>(l2 / 2 / panel_bytes, 1, 8);
    p.rows_per_sub = std::max<int64_t>(kMr, (l2 / 4 / (a.k * 4)) / kMr * kMr);
    // half of L1 for one weight panel chunk (8 columns) plus one row group chunk (6 rows), 4 bytes per value
    p.chunk_steps = std::max<int64_t>(1, l1_bytes() / 2 / ((kPanel + kMr) * 4) / kStep);
    p.n_blocks = (a.n + p.panels * kPanel - 1) / (p.panels * kPanel);
    const int64_t want = std::max<int64_t>(1, (int64_t{4} * a.n_threads + p.n_blocks - 1) / p.n_blocks);
    const int64_t chunk = (a.m + want - 1) / want;
    p.rows_per_task = std::max<int64_t>(kMr, (chunk + kMr - 1) / kMr * kMr);
    p.m_chunks = (a.m + p.rows_per_task - 1) / p.rows_per_task;
    return p;
}

// Panel layout: for each k step, four zmm; zmm q holds columns 2q and 2q + 1 of the panel, eight k values each.
// After the full steps come the k % 8 tail values of the eight columns, column by column.
void pack_panel(const DotArgs& a, const Plan& p, int64_t col0, float* dst) {
    float* tail = dst + static_cast<size_t>(kPanel) * p.k8;
    for (int64_t c = 0; c < kPanel; ++c) {
        const int64_t col = col0 + c;
        const bool live = col < a.n;
        for (int64_t s = 0; s < p.k8; s += kStep) {
            float* d = dst + (s / kStep) * 64 + (c / 2) * 16 + (c % 2) * 8;
            if (!live) {
                _mm256_storeu_ps(d, _mm256_setzero_ps());
            } else if (a.w16) {
                _mm256_storeu_ps(
                    d, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a.w16 + col * a.k + s))));
            } else {
                _mm256_storeu_ps(d, _mm256_loadu_ps(a.w32 + col * a.k + s));
            }
        }
        for (int64_t t = 0; t < p.kt; ++t) {
            float v = 0.0f;
            if (live) {
                v = a.w16 ? _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(a.w16[col * a.k + p.k8 + t])))
                          : a.w32[col * a.k + p.k8 + t];
            }
            tail[c * p.kt + t] = v;
        }
    }
}

// Continues the eight partial sums of every output of the tile over `steps` more k steps; `first` starts from zero.
// Keeping the sums in `out` between chunks of k leaves each output's order of operations unchanged.
template <int MR>
void micro(const float* a, int64_t lda, const float* panel, int64_t steps, float* out, bool first) {
    __m512 acc[MR][4];
    for (int64_t r = 0; r < MR; ++r) {
        for (int64_t q = 0; q < 4; ++q)
            acc[r][q] = first ? _mm512_setzero_ps() : _mm512_loadu_ps(out + r * 64 + q * 16);
    }
    for (int64_t s = 0; s < steps; ++s) {
        const float* ps = panel + s * 64;
        const __m512 w0 = _mm512_loadu_ps(ps), w1 = _mm512_loadu_ps(ps + 16), w2 = _mm512_loadu_ps(ps + 32),
                     w3 = _mm512_loadu_ps(ps + 48);
        for (int64_t r = 0; r < MR; ++r) {
            const __m512 av = _mm512_broadcast_f32x8(_mm256_loadu_ps(a + r * lda + s * kStep));
            acc[r][0] = _mm512_fmadd_ps(av, w0, acc[r][0]);
            acc[r][1] = _mm512_fmadd_ps(av, w1, acc[r][1]);
            acc[r][2] = _mm512_fmadd_ps(av, w2, acc[r][2]);
            acc[r][3] = _mm512_fmadd_ps(av, w3, acc[r][3]);
        }
    }
    for (int64_t r = 0; r < MR; ++r) {
        for (int64_t q = 0; q < 4; ++q) _mm512_storeu_ps(out + r * 64 + q * 16, acc[r][q]);
    }
}

struct MicroCall {
    int64_t mr;  // rows, 1 to kMr
    const float* a;
    int64_t lda;
    const float* panel;
    int64_t steps;
    float* out;
    bool first;
};

void run_micro(const MicroCall& c) {
    using Fn = void (*)(const float*, int64_t, const float*, int64_t, float*, bool);
    static constexpr Fn kByRows[kMr] = {micro<1>, micro<2>, micro<3>, micro<4>, micro<5>, micro<6>};
    kByRows[c.mr - 1](c.a, c.lda, c.panel, c.steps, c.out, c.first);
}

struct Tile {
    int64_t row0, col0;
    int64_t mr, nc;  // live rows and columns
};

// Horizontal sums of the eight partial sums of eight outputs at once, in the order of hsum8: (v0 + v4 + (v2 + v6)) +
// ((v1 + v5) + (v3 + v7)). acc holds one row of a panel: four zmm of two outputs each.
inline __m256 hsum_row8(const float* acc) {
    __m512 r[4];
    for (int64_t q = 0; q < 4; ++q) {
        const __m512 z = _mm512_loadu_ps(acc + q * 16);
        const __m512 t = _mm512_add_ps(z, _mm512_shuffle_f32x4(z, z, _MM_SHUFFLE(2, 3, 0, 1)));
        const __m512 u = _mm512_add_ps(t, _mm512_shuffle_ps(t, t, _MM_SHUFFLE(3, 2, 3, 2)));
        r[q] = _mm512_add_ps(u, _mm512_shuffle_ps(u, u, _MM_SHUFFLE(1, 1, 1, 1)));
    }
    // outputs 2q and 2q + 1 sit in lanes 0 and 8 of r[q]
    const __m512i pick = _mm512_setr_epi32(0, 8, 16, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m128 p01 = _mm512_castps512_ps128(_mm512_permutex2var_ps(r[0], pick, r[1]));
    const __m128 p23 = _mm512_castps512_ps128(_mm512_permutex2var_ps(r[2], pick, r[3]));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(p01), p23, 1);
}

// A full panel without k tail: the sums, then bias or accumulate, as vectors (the same adds as the scalar loop)
void finish_full(const DotArgs& a, const Tile& t, const float* acc) {
    for (int64_t r = 0; r < t.mr; ++r) {
        float* dst = a.out + (t.row0 + r) * a.n + t.col0;
        __m256 v = hsum_row8(acc + r * 64);
        if (a.accumulate) {
            v = _mm256_add_ps(_mm256_loadu_ps(dst), v);
        } else if (a.bias) {
            v = _mm256_add_ps(v, _mm256_loadu_ps(a.bias + t.col0));
        }
        _mm256_storeu_ps(dst, v);
    }
}

// The k tail of the first three rows of every group of four rows is rounded once (fused multiply-add) when the group
// has at least three rows, and the others in two steps. This is the rounding of the 4-column kernels of gemm_f16.cpp
// when they are compiled with FMA contraction; the groups start at row 0 of the call.
inline bool tail_is_fused(int64_t m, int64_t row) {
    const int64_t group_rows = std::min<int64_t>(4, m - row / 4 * 4);
    return row % 4 < 3 && group_rows >= 3;
}

// Horizontal sums, the k % 8 tail (plain multiply and add, as the 4-column kernels), bias, store
void finish(const DotArgs& a, const Plan& p, const Tile& t, const float* acc, const float* tail) {
    if (p.kt == 0 && t.nc == kPanel) return finish_full(a, t, acc);
    for (int64_t r = 0; r < t.mr; ++r) {
        const float* arow = a.a + (t.row0 + r) * a.k;
        const bool fused = tail_is_fused(a.m, t.row0 + r);
        float* dst = a.out + (t.row0 + r) * a.n + t.col0;
        for (int64_t c = 0; c < t.nc; ++c) {
            float v = hsum8(acc + r * 64 + (c / 2) * 16 + (c % 2) * 8);
            for (int64_t i = 0; i < p.kt; ++i) {
                const float av = arow[p.k8 + i], wv = tail[c * p.kt + i];
                if (fused) {
                    v = std::fmaf(av, wv, v);
                } else {
                    const float prod = av * wv;
                    v += prod;
                }
            }
            if (a.accumulate) {
                dst[c] += v;
            } else {
                dst[c] = a.bias ? v + a.bias[t.col0 + c] : v;
            }
        }
    }
}

void run_task(const DotArgs& a, const Plan& p, int64_t task) {
    thread_local std::vector<float> packed;
    const int64_t nb = task % p.n_blocks, mc = task / p.n_blocks;
    const int64_t col_lo = nb * p.panels * kPanel, col_hi = std::min(a.n, col_lo + p.panels * kPanel);
    const int64_t row_lo = mc * p.rows_per_task, row_hi = std::min(a.m, row_lo + p.rows_per_task);
    const int64_t n_panels = (col_hi - col_lo + kPanel - 1) / kPanel;
    const int64_t panel_floats = static_cast<int64_t>(kPanel) * a.k;
    packed.resize(static_cast<size_t>(n_panels * panel_floats));
    for (int64_t i = 0; i < n_panels; ++i) pack_panel(a, p, col_lo + i * kPanel, packed.data() + i * panel_floats);
    thread_local std::vector<float> accs;
    accs.resize(static_cast<size_t>((p.rows_per_sub / kMr + 1) * kMr * 64));
    const int64_t steps = p.k8 / kStep;
    for (int64_t sub = row_lo; sub < row_hi; sub += p.rows_per_sub) {
        const int64_t sub_hi = std::min(row_hi, sub + p.rows_per_sub);
        for (int64_t i = 0; i < n_panels; ++i) {
            const float* panel = packed.data() + i * panel_floats;
            const int64_t col0 = col_lo + i * kPanel;
            const int64_t nc = std::min<int64_t>(kPanel, col_hi - col0);
            for (int64_t c0 = 0; c0 == 0 || c0 < steps; c0 += p.chunk_steps) {
                const int64_t cs = std::min(p.chunk_steps, steps - c0);
                for (int64_t r0 = sub; r0 < sub_hi; r0 += kMr) {
                    const int64_t mr = std::min<int64_t>(kMr, sub_hi - r0);
                    run_micro({mr, a.a + r0 * a.k + c0 * kStep, a.k, panel + c0 * 64, cs,
                               accs.data() + (r0 - sub) / kMr * kMr * 64, c0 == 0});
                }
            }
            for (int64_t r0 = sub; r0 < sub_hi; r0 += kMr) {
                const int64_t mr = std::min<int64_t>(kMr, sub_hi - r0);
                finish(a, p, {r0, col0, mr, nc}, accs.data() + (r0 - sub) / kMr * kMr * 64,
                       panel + static_cast<size_t>(kPanel) * p.k8);
            }
        }
    }
}

}  // namespace

bool dot_avx512_available() {
    static const bool ok = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
               __builtin_cpu_supports("avx512vl");
    }();
    return ok;
}

void gemm_dot_avx512(const DotArgs& args) {
    const Plan plan = make_plan(args);
    const int64_t tasks = plan.n_blocks * plan.m_chunks;
    const int nt = static_cast<int>(std::min<int64_t>(std::max(args.n_threads, 1), tasks));
    if (nt <= 1) {
        for (int64_t t = 0; t < tasks; ++t) run_task(args, plan, t);
        return;
    }
    TeamPool::audio_instance().run(
        nt, [&](Team& team) { team.blocks(tasks, [&](int64_t t) { run_task(args, plan, t); }); });
}

}  // namespace tona::cpu::ops::detail
