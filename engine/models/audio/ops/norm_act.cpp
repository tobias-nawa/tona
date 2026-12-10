// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/ops/norm_act.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "cpu/team_pool.h"

namespace tona::models::audio::ops {

namespace {

inline float sigmoid_f32(float x) { return 1.0f / (1.0f + std::exp(-x)); }

}  // namespace

void layer_norm(const float* in, const float* weight, const float* bias, float* out, int rows, int d) {
    constexpr double kEps = 1e-5;
    if (d <= 0) return;
    const double inv_d = 1.0 / static_cast<double>(d);
    for (int r = 0; r < rows; ++r) {
        const float* x = in + static_cast<size_t>(r) * d;
        float* y = out + static_cast<size_t>(r) * d;
        double sum = 0.0;
        for (int i = 0; i < d; ++i) sum += static_cast<double>(x[i]);
        const double mean = sum * inv_d;
        double var = 0.0;
        for (int i = 0; i < d; ++i) {
            const double diff = static_cast<double>(x[i]) - mean;
            var += diff * diff;
        }
        const float mean_f = static_cast<float>(mean);
        const float inv_std = static_cast<float>(1.0 / std::sqrt(var * inv_d + kEps));
        for (int i = 0; i < d; ++i) {
            float v = (x[i] - mean_f) * inv_std;
            if (weight) v *= weight[i];
            if (bias) v += bias[i];
            y[i] = v;
        }
    }
}

void rms_norm(const float* in, const float* weight, float* out, int rows, int d, float eps) {
    if (d <= 0) return;
    const double inv_d = 1.0 / static_cast<double>(d);
    for (int r = 0; r < rows; ++r) {
        const float* x = in + static_cast<size_t>(r) * d;
        float* y = out + static_cast<size_t>(r) * d;
        double sum_sq = 0.0;
        for (int i = 0; i < d; ++i) {
            const double v = static_cast<double>(x[i]);
            sum_sq += v * v;
        }
        const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq * inv_d + static_cast<double>(eps)));
        for (int i = 0; i < d; ++i) {
            const float v = x[i] * inv_rms;
            y[i] = weight ? (v * weight[i]) : v;
        }
    }
}

void group_norm_one(const GroupNormArgs& args, int c0, int g_size, double inv_n) {
    double sum = 0.0;
    for (int t = 0; t < args.t_len; ++t) {
        const float* x = args.in + static_cast<size_t>(t) * args.channels + c0;
        for (int c = 0; c < g_size; ++c) sum += static_cast<double>(x[c]);
    }
    const double mean = sum * inv_n;
    double var = 0.0;
    for (int t = 0; t < args.t_len; ++t) {
        const float* x = args.in + static_cast<size_t>(t) * args.channels + c0;
        for (int c = 0; c < g_size; ++c) {
            const double diff = static_cast<double>(x[c]) - mean;
            var += diff * diff;
        }
    }
    const float mean_f = static_cast<float>(mean);
    const float inv_std = static_cast<float>(1.0 / std::sqrt(var * inv_n + static_cast<double>(args.eps)));
    for (int t = 0; t < args.t_len; ++t) {
        const float* x = args.in + static_cast<size_t>(t) * args.channels + c0;
        float* y = args.out + static_cast<size_t>(t) * args.channels + c0;
        for (int c = 0; c < g_size; ++c) {
            float v = (x[c] - mean_f) * inv_std;
            if (args.weight) v *= args.weight[c0 + c];
            if (args.bias) v += args.bias[c0 + c];
            y[c] = v;
        }
    }
}

void group_norm(const GroupNormArgs& args) {
    if (args.num_groups <= 0 || args.channels % args.num_groups != 0) {
        throw std::invalid_argument("group_norm: channels must be divisible by num_groups");
    }
    const int g_size = args.channels / args.num_groups;
    const double inv_n = 1.0 / static_cast<double>(static_cast<int64_t>(args.t_len) * g_size);
    for (int g = 0; g < args.num_groups; ++g) {
        group_norm_one(args, g * g_size, g_size, inv_n);
    }
}

void silu_inplace(float* x, size_t n, int n_threads) {
    const int64_t chunks = static_cast<int64_t>((n + 4095) / 4096);
    const int nt = (n_threads > 1 && chunks > 1) ? std::min<int>(n_threads, static_cast<int>(chunks)) : 1;
    if (nt <= 1) {
        for (size_t i = 0; i < n; ++i) x[i] = x[i] * sigmoid_f32(x[i]);
        return;
    }
    tona::cpu::TeamPool::instance().run(nt, [&](tona::cpu::Team& team) {
        team.blocks(chunks, [&](int64_t c) {
            const size_t lo = static_cast<size_t>(c) * 4096;
            const size_t hi = std::min(n, lo + 4096);
            for (size_t i = lo; i < hi; ++i) x[i] = x[i] * sigmoid_f32(x[i]);
        });
    });
}

void gelu_erf_inplace(float* x, size_t n) {
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    for (size_t i = 0; i < n; ++i) {
        x[i] = 0.5f * x[i] * (1.0f + std::erff(x[i] * kInvSqrt2));
    }
}

void relu_inplace(float* x, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (x[i] < 0.0f) x[i] = 0.0f;
    }
}

void glu(const float* in, float* out, int rows, int d, int n_threads) {
    const size_t stride2 = static_cast<size_t>(2) * d;
    auto run_row = [&](int64_t r) {
        const float* a = in + static_cast<size_t>(r) * stride2;
        const float* b = a + d;
        float* y = out + static_cast<size_t>(r) * d;
        for (int i = 0; i < d; ++i) {
            y[i] = a[i] * sigmoid_f32(b[i]);
        }
    };
    const int nt = (n_threads > 1 && rows >= 16) ? std::min(n_threads, rows) : 1;
    if (nt <= 1) {
        for (int r = 0; r < rows; ++r) run_row(r);
        return;
    }
    tona::cpu::TeamPool::instance().run(nt, [&](tona::cpu::Team& team) { team.blocks(rows, run_row); });
}

void swiglu(const float* gate, const float* up, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = gate[i] * sigmoid_f32(gate[i]) * up[i];
    }
}

void rope_neox_inplace(const RopeNeoxArgs& args) {
    const int half = args.head_dim / 2;
    std::vector<double> inv_freq(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        const double exp = -static_cast<double>(2 * i) / static_cast<double>(args.head_dim);
        inv_freq[static_cast<size_t>(i)] = std::pow(static_cast<double>(args.theta), exp);
    }
    for (int t = 0; t < args.seq_len; ++t) {
        const double pos = static_cast<double>(args.pos_offset + t);
        for (int i = 0; i < half; ++i) {
            const double ang = pos * inv_freq[static_cast<size_t>(i)];
            const float c = static_cast<float>(std::cos(ang));
            const float s = static_cast<float>(std::sin(ang));
            for (int h = 0; h < args.n_heads; ++h) {
                float* v = args.x + (static_cast<size_t>(t) * args.n_heads + h) * args.head_dim;
                const float x0 = v[i];
                const float x1 = v[i + half];
                v[i] = x0 * c - x1 * s;
                v[i + half] = x1 * c + x0 * s;
            }
        }
    }
}

void rel_pos_sinusoidal(int seq_len, int d_model, float* out) {
    if (seq_len <= 0 || d_model <= 0 || (d_model % 2) != 0) {
        throw std::invalid_argument("rel_pos_sinusoidal: invalid seq_len or odd d_model");
    }
    const int half = d_model / 2;
    std::vector<double> div_term(static_cast<size_t>(half));
    const double scale = -std::log(10000.0) / static_cast<double>(d_model);
    for (int i = 0; i < half; ++i) {
        div_term[static_cast<size_t>(i)] = std::exp(static_cast<double>(2 * i) * scale);
    }
    const int total = 2 * seq_len - 1;
    for (int idx = 0; idx < total; ++idx) {
        const double pos = static_cast<double>((seq_len - 1) - idx);
        float* row = out + static_cast<size_t>(idx) * d_model;
        for (int i = 0; i < half; ++i) {
            const double ang = pos * div_term[static_cast<size_t>(i)];
            const size_t base = static_cast<size_t>(i) * 2;
            row[base] = static_cast<float>(std::sin(ang));
            row[base + 1] = static_cast<float>(std::cos(ang));
        }
    }
}

void rel_shift(const float* in, float* out, int n_heads, int seq_len) {
    const int raw_cols = 2 * seq_len - 1;
    for (int h = 0; h < n_heads; ++h) {
        const float* in_h = in + static_cast<size_t>(h) * seq_len * raw_cols;
        float* out_h = out + static_cast<size_t>(h) * seq_len * seq_len;
        for (int i = 0; i < seq_len; ++i) {
            const float* src = in_h + static_cast<size_t>(i) * raw_cols;
            float* dst = out_h + static_cast<size_t>(i) * seq_len;
            const int base = (seq_len - 1) - i;
            for (int j = 0; j < seq_len; ++j) {
                dst[j] = src[base + j];
            }
        }
    }
}

}  // namespace tona::models::audio::ops
