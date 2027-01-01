// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Internal deterministic F32 primitives shared between encoder_ref.cpp and encoder_ref_towers.cpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "cpu/team_pool.h"
#include "media/image/encoder_ref.h"

namespace tona::vision::ref_detail {

// Weights of one linear layer: w is row-major [out][in], b is optional [out]
struct Dense {
    const std::vector<float>& w;
    const std::vector<float>* b;
    int in, out;
};

inline void linear(const std::vector<float>& x, int n, const Dense& l, std::vector<float>& y) {
    const int in = l.in, out = l.out;
    const std::vector<float>& w = l.w;
    const std::vector<float>* b = l.b;
    y.assign(size_t(n) * out, 0.0f);
    cpu::parallel_for(n, [&](int64_t r) {
        const float* xr = &x[size_t(r) * in];
        for (int o = 0; o < out; o++) {
            const float* wr = &w[size_t(o) * in];
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int i = 0;
            for (; i + 8 <= in; i += 8)
                for (int k = 0; k < 8; k++) acc[k] += xr[i + k] * wr[i + k];
            float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
            for (; i < in; i++) s += xr[i] * wr[i];
            y[size_t(r) * out + o] = s + (b ? (*b)[size_t(o)] : 0.0f);
        }
    });
}

inline void layer_norm(std::vector<float>& x, int n, int d, const std::vector<float>& w, const std::vector<float>& b,
                       float eps) {
    cpu::parallel_for(n, [&](int64_t r) {
        float* p = &x[size_t(r) * d];
        double mean = 0;
        for (int i = 0; i < d; i++) mean += p[i];
        mean /= d;
        double var = 0;
        for (int i = 0; i < d; i++) var += (p[i] - mean) * (p[i] - mean);
        const float inv = 1.0f / std::sqrt(float(var / d) + eps);
        for (int i = 0; i < d; i++) p[i] = (p[i] - float(mean)) * inv * w[size_t(i)] + b[size_t(i)];
    });
}

inline void rms_norm(std::vector<float>& x, int n, int d, const std::vector<float>& w, float eps) {
    cpu::parallel_for(n, [&](int64_t r) {
        float* p = &x[size_t(r) * d];
        double ss = 0;
        for (int i = 0; i < d; i++) ss += double(p[i]) * double(p[i]);
        const float inv = 1.0f / std::sqrt(float(ss / d) + eps);
        for (int i = 0; i < d; i++) p[i] = p[i] * inv * w[size_t(i)];
    });
}

// ggml_gelu: tanh approximation
inline float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.79788456080286535588f * x * (1.0f + 0.044715f * x * x)));
}

// Exact erf GELU (Inkling2v, Nemotron Omni)
inline float gelu_erf(float x) { return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f)); }

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

inline float relu_sqr(float x) { return x > 0.0f ? x * x : 0.0f; }

inline void pack_qkv(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v, int n,
                     int E, std::vector<float>& qkv) {
    qkv.resize(size_t(n) * 3 * E);
    cpu::parallel_for(n, [&](int64_t r) {
        float* dst = &qkv[size_t(r) * 3 * E];
        std::copy_n(&q[size_t(r) * E], E, dst);
        std::copy_n(&k[size_t(r) * E], E, dst + E);
        std::copy_n(&v[size_t(r) * E], E, dst + 2 * size_t(E));
    });
}

// 2D RoPE with adjacent pairs (2i, 2i+1) split at D/2. pos holds (pos_a, pos_b) per token.
inline void rope_normal(std::vector<float>& qkv, int n, const TowerDims& d, const std::vector<std::pair<int, int>>& pos,
                        bool interleave_freq) {
    const int heads = d.n_head, D = d.head_dim(), E = d.n_embd;
    const int half = D / 2, quarter = D / 4;
    const float scale = std::pow(10000.0f, -2.0f / float(half));
    const float odd_scale = interleave_freq ? std::pow(10000.0f, -2.0f / float(D)) : 1.0f;
    cpu::parallel_for(n, [&](int64_t r) {
        std::vector<float> c(size_t(half), 0.0f), s(size_t(half), 0.0f);
        float ta = float(pos[size_t(r)].first);
        for (int k = 0; k < quarter; k++) c[size_t(k)] = std::cos(ta), s[size_t(k)] = std::sin(ta), ta *= scale;
        float tb = float(pos[size_t(r)].second) * odd_scale;
        for (int k = 0; k < quarter; k++) {
            const size_t idx = size_t(quarter) + size_t(k);
            c[idx] = std::cos(tb), s[idx] = std::sin(tb), tb *= scale;
        }
        for (int which = 0; which < 2; which++) {
            for (int h = 0; h < heads; h++) {
                float* p = &qkv[size_t(r) * 3 * E + size_t(which) * E + size_t(h) * D];
                for (int i = 0; i < half; i++) {
                    const size_t j = size_t(i) * 2;
                    const float x0 = p[j], x1 = p[j + 1];
                    p[j] = x0 * c[size_t(i)] - x1 * s[size_t(i)];
                    p[j + 1] = x0 * s[size_t(i)] + x1 * c[size_t(i)];
                }
            }
        }
    });
}

inline void attention(const std::vector<float>& qkv, int n, int E, int heads, std::vector<float>& out) {
    const int D = E / heads;
    const float scale = 1.0f / std::sqrt(float(D));
    out.assign(size_t(n) * E, 0.0f);
    const int64_t total = static_cast<int64_t>(heads) * n;
    if (total <= 0) return;
    const int nt = static_cast<int>(std::min<int64_t>(cpu::default_threads(), total));
    cpu::TeamPool::instance().run(nt, [&](cpu::Team& team) {
        std::vector<float> sc(static_cast<size_t>(n), 0.0f);
        team.blocks(total, [&](int64_t idx) {
            const int h = static_cast<int>(idx / n), i = static_cast<int>(idx % n);
            const float* q = &qkv[size_t(i) * 3 * E + size_t(h) * D];
            float mx = -INFINITY;
            for (int j = 0; j < n; j++) {
                const float* k = &qkv[size_t(j) * 3 * E + E + size_t(h) * D];
                float a = 0;
                for (int d = 0; d < D; d++) a += q[d] * k[d];
                sc[size_t(j)] = a * scale;
                mx = std::max(mx, sc[size_t(j)]);
            }
            float sum = 0;
            for (int j = 0; j < n; j++) sum += (sc[size_t(j)] = std::exp(sc[size_t(j)] - mx));
            float* o = &out[size_t(i) * E + size_t(h) * D];
            for (int j = 0; j < n; j++) {
                const float w = sc[size_t(j)] / sum;
                const float* v = &qkv[size_t(j) * 3 * E + 2 * size_t(E) + size_t(h) * D];
                for (int d = 0; d < D; d++) o[d] += w * v[d];
            }
        });
    });
}

inline float patch_dot(const float* w_e, const std::vector<float>& img, size_t plane, int img_w, int P, PatchPos loc) {
    float acc = 0;
    for (int c = 0; c < 3; c++)
        for (int ky = 0; ky < P; ky++)
            for (int kx = 0; kx < P; kx++)
                acc += w_e[(size_t(c) * P + ky) * P + kx] *
                       img[c * plane + size_t(loc.y * P + ky) * img_w + size_t(loc.x * P + kx)];
    return acc;
}

std::vector<float> position_rows_raster(const Mmproj& tower, const Plan& plan);
std::vector<float> embed_inkling2v(const Mmproj& tower, const Image& resized, const Plan& plan);
std::vector<float> embed_pixtral(const Mmproj& tower, const Image& resized, const Plan& plan);
std::vector<float> embed_nemotron_omni(const Mmproj& tower, const Image& resized, const Plan& plan);
std::vector<float> encode_inkling2v(const Mmproj& tower, const Image& resized, const Plan& plan);
std::vector<float> encode_pixtral(const Mmproj& tower, const Image& resized, const Plan& plan);
std::vector<float> encode_nemotron_omni(const Mmproj& tower, const Image& resized, const Plan& plan);

}  // namespace tona::vision::ref_detail
