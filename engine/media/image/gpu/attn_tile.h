// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Tiling constants, shared-memory budget invariants, and pure C++ online-softmax reference for the vision attention of
// the GPU tower encoders (HIP and CUDA run the same kernel, gpu/tower_kernels.h).
#pragma once

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tona::vision::dev {

constexpr int kAttnBlockThreads = 256;
constexpr int kAttnMaxHeadDim = 128;
constexpr int kAttnMaxWaves = 32;  // upper bound on waves per 256-thread block (wave32: 8, wave64: 4)
constexpr int kAttnTile = 256;     // K/V tile length per online-softmax step (one score per thread)
// Static shared memory per block that every target launches without opt-in: 48 KiB on NVIDIA (CUDA programming guide,
// shared memory), below the 64 KiB LDS of RDNA3, RDNA4 and CDNA
constexpr size_t kMaxStaticSharedBytes = 49152;

static_assert(kAttnTile == kAttnBlockThreads, "k_attention maps one score element per thread per tile");

struct AttnArgs {
    const float* qkv;  // [n][3 E], Q and K already rotated
    float* out;        // [n][E]
    int n, heads, D, E;
};

constexpr size_t attn_static_lds_bytes() {
    return (size_t(kAttnMaxWaves) + size_t(kAttnMaxHeadDim) + size_t(kAttnTile)) * sizeof(float);
}

constexpr size_t attn_dynamic_lds_bytes() { return 0; }

static_assert(attn_static_lds_bytes() + attn_dynamic_lds_bytes() <= kMaxStaticSharedBytes,
              "vision attention LDS exceeds 48 KiB static shared memory");

constexpr bool attn_grid_valid(int grid_w, int grid_h) {
    if (grid_w <= 0 || grid_h <= 0) return false;
    const int64_t n = int64_t(grid_w) * int64_t(grid_h);
    return n > 0 && n <= INT_MAX && (n % 4) == 0;
}

constexpr bool attn_head_valid(int n_embd, int n_head) {
    if (n_embd <= 0 || n_head <= 0 || (n_embd % n_head) != 0) return false;
    const int d = n_embd / n_head;
    return d > 0 && d <= kAttnMaxHeadDim && (d % 4) == 0;
}

inline float attn_dot_f32(const float* a, const float* b, int d) {
    float s = 0.0f;
    for (int k = 0; k < d; k++) s += a[k] * b[k];
    return s;
}

// Pure C++ host mirror of dev::k_attention's tiled online-softmax recurrence for query i and head h.
inline void tiled_online_attention_row(const AttnArgs& a, int i, int h) {
    if (a.n <= 0 || a.D <= 0 || a.D > kAttnMaxHeadDim) return;
    const size_t qkv_stride = size_t(3) * size_t(a.E);
    const float* q = a.qkv + size_t(i) * qkv_stride + size_t(h) * size_t(a.D);
    const float* k_base = a.qkv + size_t(a.E) + size_t(h) * size_t(a.D);
    const float* v_base = a.qkv + size_t(2) * size_t(a.E) + size_t(h) * size_t(a.D);
    const float scale = 1.0f / std::sqrt(float(a.D));

    float m_prev = -INFINITY;
    float l_prev = 0.0f;
    float acc[kAttnMaxHeadDim] = {};
    float sc[kAttnTile] = {};

    for (int t0 = 0; t0 < a.n; t0 += kAttnTile) {
        const int tile_len = (a.n - t0 < kAttnTile) ? (a.n - t0) : kAttnTile;
        float tile_max = -INFINITY;
        for (int j = 0; j < tile_len; j++) {
            const float* k = k_base + size_t(t0 + j) * qkv_stride;
            sc[j] = attn_dot_f32(q, k, a.D) * scale;
            tile_max = std::fmax(tile_max, sc[j]);
        }
        const float m_new = std::fmax(m_prev, tile_max);
        const float alpha = (l_prev > 0.0f) ? std::exp(m_prev - m_new) : 0.0f;
        float tile_sum = 0.0f;
        for (int j = 0; j < tile_len; j++) {
            const float p = (m_new > -INFINITY) ? std::exp(sc[j] - m_new) : 0.0f;
            sc[j] = p;
            tile_sum += p;
        }
        for (int d = 0; d < a.D; d++) {
            float o = acc[d] * alpha;
            for (int j = 0; j < tile_len; j++) o += sc[j] * v_base[size_t(t0 + j) * qkv_stride + size_t(d)];
            acc[d] = o;
        }
        l_prev = l_prev * alpha + tile_sum;
        m_prev = m_new;
    }

    float* out_row = a.out + size_t(i) * size_t(a.E) + size_t(h) * size_t(a.D);
    for (int d = 0; d < a.D; d++) out_row[d] = (l_prev > 0.0f) ? (acc[d] / l_prev) : 0.0f;
}

}  // namespace tona::vision::dev
