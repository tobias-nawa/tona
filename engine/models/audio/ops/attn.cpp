// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/ops/attn.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "cpu/team_pool.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define TONA_AUDIO_ATTN_AVX2 1
#endif

namespace tona::models::audio::ops {

namespace {

inline float dot_f32(const float* a, const float* b, int d) {
#ifdef TONA_AUDIO_ATTN_AVX2
    __m256 v0 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < d; i += 8) {
        v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), v0);
    }
    __m128 lo = _mm256_castps256_ps128(v0);
    __m128 hi = _mm256_extractf128_ps(v0, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float acc = _mm_cvtss_f32(s);
    for (; i < d; ++i) acc += a[i] * b[i];
    return acc;
#else
    float acc = 0.0f;
    for (int i = 0; i < d; ++i) acc += a[i] * b[i];
    return acc;
#endif
}

inline void axpy_f32(float* dst, const float* src, float w, int d) {
#ifdef TONA_AUDIO_ATTN_AVX2
    const __m256 vw = _mm256_set1_ps(w);
    int i = 0;
    for (; i + 7 < d; i += 8) {
        const __m256 cur = _mm256_loadu_ps(dst + i);
        const __m256 val = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vw, val, cur));
    }
    for (; i < d; ++i) dst[i] += w * src[i];
#else
    for (int i = 0; i < d; ++i) dst[i] += w * src[i];
#endif
}

void softmax_inplace(float* scores, int n) {
    float max_v = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < n; ++j) max_v = std::max(max_v, scores[j]);
    float sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        const float e = std::exp(scores[j] - max_v);
        scores[j] = e;
        sum += e;
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int j = 0; j < n; ++j) scores[j] *= inv;
}

void sdpa_head(const SdpaArgs& args, int h, bool causal, SdpaScratch& sc) {
    const int d = args.head_dim;
    const int kv_h = (args.n_kv_heads > 0) ? (h * args.n_kv_heads / args.n_heads) : h;
    const int q_stride = args.n_heads * d;
    const int kv_stride = (args.n_kv_heads > 0 ? args.n_kv_heads : args.n_heads) * d;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    sc.scores.resize(static_cast<size_t>(args.t_kv));

    const size_t h_off = static_cast<size_t>(h) * d;
    const size_t kv_off = static_cast<size_t>(kv_h) * d;
    for (int i = 0; i < args.t_q; ++i) {
        const int j_end = causal ? std::min(args.t_kv, args.causal_offset + i + 1) : args.t_kv;
        if (j_end <= 0) continue;
        const float* qi = args.q + static_cast<size_t>(i) * q_stride + h_off;
        for (int j = 0; j < j_end; ++j) {
            const float* kj = args.k + static_cast<size_t>(j) * kv_stride + kv_off;
            sc.scores[static_cast<size_t>(j)] = dot_f32(qi, kj, d) * scale;
        }
        softmax_inplace(sc.scores.data(), j_end);
        float* oi = args.out + static_cast<size_t>(i) * q_stride + h_off;
        std::fill_n(oi, d, 0.0f);
        for (int j = 0; j < j_end; ++j) {
            const float* vj = args.v + static_cast<size_t>(j) * kv_stride + kv_off;
            axpy_f32(oi, vj, sc.scores[static_cast<size_t>(j)], d);
        }
    }
}

void run_sdpa_heads(const SdpaArgs& args, bool causal) {
    if (args.t_q <= 0 || args.t_kv <= 0 || args.n_heads <= 0) return;
    const int nt = (args.n_threads > 1 && args.n_heads > 1) ? std::min(args.n_threads, args.n_heads) : 1;
    std::vector<SdpaScratch> local_sc;
    auto& sc = args.scratch ? *args.scratch : local_sc;
    if (sc.size() < static_cast<size_t>(nt)) sc.resize(static_cast<size_t>(nt));
    if (nt <= 1) {
        for (int h = 0; h < args.n_heads; ++h) sdpa_head(args, h, causal, sc[0]);
        return;
    }
    tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) {
        SdpaScratch& my_sc = sc[static_cast<size_t>(team.tid())];
        team.blocks(args.n_heads, [&](int64_t h) { sdpa_head(args, static_cast<int>(h), causal, my_sc); });
    });
}

void relpos_head(const RelPosSdpaArgs& args, int h, RelPosScratch& sc) {
    const int t = args.t_len;
    const int d = args.head_dim;
    const int stride = args.n_heads * d;
    const int p_len = 2 * t - 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    const float* u = args.pos_bias_u + static_cast<size_t>(h) * d;
    const float* v_bias = args.pos_bias_v + static_cast<size_t>(h) * d;

    // Pack head h into contiguous L2-resident buffers so K/V/P scans have unit stride instead of stride n_heads*d.
    const size_t h_off = static_cast<size_t>(h) * d;
    sc.kh.resize(static_cast<size_t>(t) * d);
    sc.vh.resize(static_cast<size_t>(t) * d);
    sc.ph.resize(static_cast<size_t>(p_len) * d);
    for (int j = 0; j < t; ++j) {
        std::copy_n(args.k + static_cast<size_t>(j) * stride + h_off, d, sc.kh.data() + static_cast<size_t>(j) * d);
        std::copy_n(args.v + static_cast<size_t>(j) * stride + h_off, d, sc.vh.data() + static_cast<size_t>(j) * d);
    }
    for (int m = 0; m < p_len; ++m) {
        std::copy_n(args.p + static_cast<size_t>(m) * stride + h_off, d, sc.ph.data() + static_cast<size_t>(m) * d);
    }

    sc.qu.resize(static_cast<size_t>(d));
    sc.qv.resize(static_cast<size_t>(d));
    sc.scores.resize(static_cast<size_t>(t));

    for (int i = 0; i < t; ++i) {
        const float* qi = args.q + static_cast<size_t>(i) * stride + h_off;
        for (int c = 0; c < d; ++c) {
            sc.qu[static_cast<size_t>(c)] = qi[c] + u[c];
            sc.qv[static_cast<size_t>(c)] = qi[c] + v_bias[c];
        }
        const int pos_base = (t - 1) - i;
        for (int j = 0; j < t; ++j) {
            const float ac = dot_f32(sc.qu.data(), sc.kh.data() + static_cast<size_t>(j) * d, d);
            const float bd = dot_f32(sc.qv.data(), sc.ph.data() + static_cast<size_t>(pos_base + j) * d, d);
            sc.scores[static_cast<size_t>(j)] = (ac + bd) * scale;
        }
        softmax_inplace(sc.scores.data(), t);
        float* oi = args.out + static_cast<size_t>(i) * stride + h_off;
        std::fill_n(oi, d, 0.0f);
        for (int j = 0; j < t; ++j) {
            axpy_f32(oi, sc.vh.data() + static_cast<size_t>(j) * d, sc.scores[static_cast<size_t>(j)], d);
        }
    }
}

}  // namespace

void sdpa_bidirectional(const SdpaArgs& args) { run_sdpa_heads(args, false); }
void sdpa_causal_gqa(const SdpaArgs& args) { run_sdpa_heads(args, true); }
void sdpa_cross(const SdpaArgs& args) { run_sdpa_heads(args, false); }

void sdpa_relpos(const RelPosSdpaArgs& args) {
    if (args.t_len <= 0 || args.n_heads <= 0) return;
    const int nt = (args.n_threads > 1 && args.n_heads > 1) ? std::min(args.n_threads, args.n_heads) : 1;
    std::vector<RelPosScratch> local_sc;
    auto& sc = args.scratch ? *args.scratch : local_sc;
    if (sc.size() < static_cast<size_t>(nt)) sc.resize(static_cast<size_t>(nt));
    if (nt <= 1) {
        for (int h = 0; h < args.n_heads; ++h) relpos_head(args, h, sc[0]);
        return;
    }
    tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) {
        RelPosScratch& my_sc = sc[static_cast<size_t>(team.tid())];
        team.blocks(args.n_heads, [&](int64_t h) { relpos_head(args, static_cast<int>(h), my_sc); });
    });
}

}  // namespace tona::models::audio::ops
