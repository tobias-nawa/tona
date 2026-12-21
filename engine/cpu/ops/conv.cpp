// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "cpu/ops/conv.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "cpu/ops/gemm_blocked.h"
#include "cpu/team_pool.h"

namespace tona::cpu::ops {

namespace {

float conv2d_dot_3x3(const Conv2dArgs& args, int ho, int wo, int oc) {
    const int c_in = args.c_in;
    float acc = args.bias ? args.bias[oc] : 0.0f;
    const float* w_oc = args.weight + static_cast<size_t>(oc) * c_in * 9;
    for (int kh = 0; kh < 3; ++kh) {
        const int hi = ho * 2 + kh - 1;
        if (hi < 0 || hi >= args.h_in) continue;
        for (int kw = 0; kw < 3; ++kw) {
            const int wi = wo * 2 + kw - 1;
            if (wi < 0 || wi >= args.w_in) continue;
            const float* x = args.in + (static_cast<size_t>(hi) * args.w_in + wi) * c_in;
            const int kidx = kh * 3 + kw;
            for (int ic = 0; ic < c_in; ++ic) {
                acc += x[ic] * w_oc[static_cast<size_t>(ic) * 9 + kidx];
            }
        }
    }
    return (args.relu && acc < 0.0f) ? 0.0f : acc;
}

void conv2d_row(const Conv2dArgs& args, int ho, int w_out) {
    for (int wo = 0; wo < w_out; ++wo) {
        float* dst = args.out + (static_cast<size_t>(ho) * w_out + wo) * args.c_out;
        for (int oc = 0; oc < args.c_out; ++oc) {
            dst[oc] = conv2d_dot_3x3(args, ho, wo, oc);
        }
    }
}

void init_and_relu_pixel(float* dst, const float* bias, int c) {
    if (bias) {
        std::copy_n(bias, c, dst);
    } else {
        std::fill_n(dst, c, 0.0f);
    }
}

void apply_relu_vec(float* dst, int c) {
    for (int i = 0; i < c; ++i) {
        if (dst[i] < 0.0f) dst[i] = 0.0f;
    }
}

void dw_conv2d_pixel(const Conv2dArgs& args, const float* w_k_c, int ho, int wo, float* dst) {
    const int c = args.c_in;
    init_and_relu_pixel(dst, args.bias, c);
    for (int kh = 0; kh < 3; ++kh) {
        const int hi = ho * 2 + kh - 1;
        if (hi < 0 || hi >= args.h_in) continue;
        for (int kw = 0; kw < 3; ++kw) {
            const int wi = wo * 2 + kw - 1;
            if (wi < 0 || wi >= args.w_in) continue;
            const float* x = args.in + (static_cast<size_t>(hi) * args.w_in + wi) * c;
            const float* w = w_k_c + static_cast<size_t>(kh * 3 + kw) * c;
            for (int ch = 0; ch < c; ++ch) dst[ch] += x[ch] * w[ch];
        }
    }
    if (args.relu) apply_relu_vec(dst, c);
}

void dw_conv2d_row(const Conv2dArgs& args, const float* w_k_c, int ho, int w_out) {
    for (int wo = 0; wo < w_out; ++wo) {
        float* dst = args.out + (static_cast<size_t>(ho) * w_out + wo) * args.c_in;
        dw_conv2d_pixel(args, w_k_c, ho, wo, dst);
    }
}

int64_t conv1d_out_len(const Conv1dArgs& args) {
    if (args.t_in <= 0 || args.kernel <= 0 || args.stride <= 0 || args.dilation <= 0 || args.pad < 0 ||
        args.pad > std::numeric_limits<int64_t>::max() / 4) {
        return 0;
    }
    const int64_t eff_k = static_cast<int64_t>(args.kernel - 1) * args.dilation + 1;
    const int64_t num = static_cast<int64_t>(args.t_in) + 2 * args.pad - eff_k;
    return (num < 0) ? 0 : (num / args.stride + 1);
}

void dw_conv1d_step(const Conv1dArgs& args, const float* w_k_c, int to) {
    const int c = args.c_in;
    float* dst = args.out + static_cast<size_t>(to) * c;
    if (args.bias) {
        std::copy_n(args.bias, c, dst);
    } else {
        std::fill_n(dst, c, 0.0f);
    }
    for (int k = 0; k < args.kernel; ++k) {
        const int64_t ti = static_cast<int64_t>(to) * args.stride + static_cast<int64_t>(k) * args.dilation - args.pad;
        if (ti < 0 || ti >= args.t_in) continue;
        const float* x = args.in + static_cast<size_t>(ti) * c;
        const float* w = w_k_c + static_cast<size_t>(k) * c;
        for (int ch = 0; ch < c; ++ch) {
            dst[ch] += x[ch] * w[ch];
        }
    }
    if (args.bn) {
        for (int ch = 0; ch < c; ++ch) {
            dst[ch] = dst[ch] * args.bn->scale[static_cast<size_t>(ch)] + args.bn->shift[static_cast<size_t>(ch)];
        }
    }
}

}  // namespace

constexpr int kConvOcBlock = 8;

std::vector<float> pack_conv2d_c1_3x3(const float* weight, int c_out) {
    std::vector<float> out(static_cast<size_t>(9) * c_out);
    for (int oc = 0; oc < c_out; ++oc) {
        for (int k = 0; k < 9; ++k) {
            out[static_cast<size_t>(k) * c_out + oc] = weight[static_cast<size_t>(oc) * 9 + k];
        }
    }
    return out;
}

std::vector<float> pack_dw_conv2d_3x3(const float* weight, int channels) {
    return pack_conv2d_c1_3x3(weight, channels);
}

std::vector<float> pack_conv1d_okc(const float* weight, int c_out, int c_in, int kernel) {
    // Blocks of eight output channels as [block][tap][input channel][8], so that one input value meets eight weights in
    // one vector; the channels after the last full block stay [channel][tap][input channel].
    std::vector<float> out(static_cast<size_t>(c_out) * kernel * c_in);
    const int blocks = c_out / kConvOcBlock;
    const size_t per_oc = static_cast<size_t>(kernel) * c_in;
    for (int oc = 0; oc < c_out; ++oc) {
        for (int ic = 0; ic < c_in; ++ic) {
            for (int k = 0; k < kernel; ++k) {
                const size_t src = (static_cast<size_t>(oc) * c_in + ic) * kernel + k;
                size_t dst = static_cast<size_t>(oc) * per_oc + static_cast<size_t>(k) * c_in + ic;
                if (oc < blocks * kConvOcBlock) {
                    dst = static_cast<size_t>(oc / kConvOcBlock) * kConvOcBlock * per_oc +
                          (static_cast<size_t>(k) * c_in + ic) * kConvOcBlock + (oc % kConvOcBlock);
                }
                out[dst] = weight[src];
            }
        }
    }
    return out;
}

std::vector<float> pack_dw_conv1d_kc(const float* weight, int channels, int kernel) {
    std::vector<float> out(static_cast<size_t>(kernel) * channels);
    for (int ch = 0; ch < channels; ++ch) {
        for (int k = 0; k < kernel; ++k) {
            out[static_cast<size_t>(k) * channels + ch] = weight[static_cast<size_t>(ch) * kernel + k];
        }
    }
    return out;
}

FoldedBatchNorm1d fold_batch_norm_1d(const float* weight, const float* bias, const float* running_mean,
                                     const float* running_var, int channels, float eps) {
    FoldedBatchNorm1d out;
    out.scale.resize(static_cast<size_t>(channels));
    out.shift.resize(static_cast<size_t>(channels));
    for (int c = 0; c < channels; ++c) {
        const double inv_std = 1.0 / std::sqrt(static_cast<double>(running_var[c]) + static_cast<double>(eps));
        const double s = static_cast<double>(weight[c]) * inv_std;
        out.scale[static_cast<size_t>(c)] = static_cast<float>(s);
        out.shift[static_cast<size_t>(c)] =
            static_cast<float>(static_cast<double>(bias[c]) - static_cast<double>(running_mean[c]) * s);
    }
    return out;
}

void conv2d_c1_pixel(const Conv2dArgs& args, const float* w_k_oc, int ho, int wo, float* dst) {
    const int c_out = args.c_out;
    init_and_relu_pixel(dst, args.bias, c_out);
    for (int kh = 0; kh < 3; ++kh) {
        const int hi = ho * 2 + kh - 1;
        if (hi < 0 || hi >= args.h_in) continue;
        for (int kw = 0; kw < 3; ++kw) {
            const int wi = wo * 2 + kw - 1;
            if (wi < 0 || wi >= args.w_in) continue;
            const float x = args.in[static_cast<size_t>(hi) * args.w_in + wi];
            const float* w = w_k_oc + static_cast<size_t>(kh * 3 + kw) * c_out;
            for (int oc = 0; oc < c_out; ++oc) dst[oc] += x * w[oc];
        }
    }
    if (args.relu) apply_relu_vec(dst, c_out);
}

void conv2d_c1_row(const Conv2dArgs& args, const float* w_k_oc, int ho, int w_out) {
    for (int wo = 0; wo < w_out; ++wo) {
        float* dst = args.out + (static_cast<size_t>(ho) * w_out + wo) * args.c_out;
        conv2d_c1_pixel(args, w_k_oc, ho, wo, dst);
    }
}

void conv2d_3x3_s2_f32(const Conv2dArgs& args) {
    const int h_out = conv_s2_out_dim(args.h_in);
    const int w_out = conv_s2_out_dim(args.w_in);
    if (h_out == 0 || w_out == 0) return;
    const int nt = (args.n_threads > 1 && h_out >= 8) ? std::min(args.n_threads, h_out) : 1;
    if (args.c_in == 1) {
        std::vector<float> tmp;
        const float* w_k_oc = args.weight;
        if (!args.weight_packed) {
            tmp = pack_conv2d_c1_3x3(args.weight, args.c_out);
            w_k_oc = tmp.data();
        }
        if (nt <= 1) {
            for (int ho = 0; ho < h_out; ++ho) conv2d_c1_row(args, w_k_oc, ho, w_out);
            return;
        }
        tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) {
            team.blocks(h_out, [&](int64_t ho) { conv2d_c1_row(args, w_k_oc, static_cast<int>(ho), w_out); });
        });
        return;
    }
    if (nt <= 1) {
        for (int ho = 0; ho < h_out; ++ho) conv2d_row(args, ho, w_out);
        return;
    }
    tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) {
        team.blocks(h_out, [&](int64_t ho) { conv2d_row(args, static_cast<int>(ho), w_out); });
    });
}

void dw_conv2d_3x3_s2_f32(const Conv2dArgs& args) {
    if (args.c_in != args.c_out) throw std::invalid_argument("dw_conv2d_3x3_s2_f32: c_in must equal c_out");
    const int h_out = conv_s2_out_dim(args.h_in);
    const int w_out = conv_s2_out_dim(args.w_in);
    if (h_out == 0 || w_out == 0) return;
    std::vector<float> tmp;
    const float* w_k_c = args.weight;
    if (!args.weight_packed) {
        tmp = pack_dw_conv2d_3x3(args.weight, args.c_in);
        w_k_c = tmp.data();
    }
    const int nt = (args.n_threads > 1 && h_out >= 8) ? std::min(args.n_threads, h_out) : 1;
    if (nt <= 1) {
        for (int ho = 0; ho < h_out; ++ho) dw_conv2d_row(args, w_k_c, ho, w_out);
        return;
    }
    tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) {
        team.blocks(h_out, [&](int64_t ho) { dw_conv2d_row(args, w_k_c, static_cast<int>(ho), w_out); });
    });
}

void pw_conv2d_1x1_f32(const Conv2dArgs& args) {
    const int64_t m = static_cast<int64_t>(args.h_in) * args.w_in;
    gemm_f32_blocked(
        GemmF32Args{args.in, args.weight, args.bias, args.out, m, args.c_in, args.c_out, args.n_threads, false});
    if (args.relu) {
        const size_t total = static_cast<size_t>(m) * args.c_out;
        for (size_t i = 0; i < total; ++i) {
            if (args.out[i] < 0.0f) args.out[i] = 0.0f;
        }
    }
}

// Output channels computed together: each keeps its own accumulator and adds its terms in the order of the one-channel
// loop (kernel tap, then input channel), so the result is the same; the eight weights of one input value lie side by
// side (pack_conv1d_okc), so the eight chains are one vector the compiler can use. The boundary head of the timestamps
// is a chain of such convolutions.
void conv1d_block(const Conv1dArgs& args, const float* w_block, int to, int oc) {
    float acc[kConvOcBlock];
    for (int j = 0; j < kConvOcBlock; ++j) acc[j] = args.bias ? args.bias[oc + j] : 0.0f;
    for (int k = 0; k < args.kernel; ++k) {
        const int64_t ti = static_cast<int64_t>(to) * args.stride + static_cast<int64_t>(k) * args.dilation - args.pad;
        if (ti < 0 || ti >= args.t_in) continue;
        const float* x = args.in + static_cast<size_t>(ti) * args.c_in;
        const float* w = w_block + static_cast<size_t>(k) * args.c_in * kConvOcBlock;
        for (int ic = 0; ic < args.c_in; ++ic) {
            for (int j = 0; j < kConvOcBlock; ++j) acc[j] += x[ic] * w[static_cast<size_t>(ic) * kConvOcBlock + j];
        }
    }
    float* dst = args.out + static_cast<size_t>(to) * args.c_out + oc;
    for (int j = 0; j < kConvOcBlock; ++j) dst[j] = acc[j];
}

void conv1d_channel(const Conv1dArgs& args, const float* w_oc, int to, int oc) {
    float acc = args.bias ? args.bias[oc] : 0.0f;
    for (int k = 0; k < args.kernel; ++k) {
        const int64_t ti = static_cast<int64_t>(to) * args.stride + static_cast<int64_t>(k) * args.dilation - args.pad;
        if (ti < 0 || ti >= args.t_in) continue;
        const float* x = args.in + static_cast<size_t>(ti) * args.c_in;
        const float* w = w_oc + static_cast<size_t>(k) * args.c_in;
        for (int ic = 0; ic < args.c_in; ++ic) acc += x[ic] * w[ic];
    }
    args.out[static_cast<size_t>(to) * args.c_out + oc] = acc;
}

void conv1d_step(const Conv1dArgs& args, const float* w_packed, int to) {
    const size_t per_oc = static_cast<size_t>(args.kernel) * args.c_in;
    int oc = 0;
    for (; oc + kConvOcBlock <= args.c_out; oc += kConvOcBlock) {
        conv1d_block(args, w_packed + static_cast<size_t>(oc) * per_oc, to, oc);
    }
    for (; oc < args.c_out; ++oc) conv1d_channel(args, w_packed + static_cast<size_t>(oc) * per_oc, to, oc);
}

void conv1d_f32(const Conv1dArgs& args) {
    const int64_t t_out_i64 = conv1d_out_len(args);
    if (t_out_i64 <= 0 || t_out_i64 > std::numeric_limits<int>::max()) return;
    const int t_out = static_cast<int>(t_out_i64);
    std::vector<float> tmp;
    const float* w_okc = args.weight;
    if (!args.weight_packed) {
        tmp = pack_conv1d_okc(args.weight, args.c_out, args.c_in, args.kernel);
        w_okc = tmp.data();
    }
    const int nt = (args.n_threads > 1 && t_out >= 16) ? std::min(args.n_threads, t_out) : 1;
    if (nt <= 1) {
        for (int to = 0; to < t_out; ++to) conv1d_step(args, w_okc, to);
        return;
    }
    tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) {
        team.blocks(t_out, [&](int64_t to) { conv1d_step(args, w_okc, static_cast<int>(to)); });
    });
}

void dw_conv1d_f32(const Conv1dArgs& args) {
    if (args.c_in != args.c_out) throw std::invalid_argument("dw_conv1d_f32: c_in must equal c_out");
    const int64_t t_out_i64 = conv1d_out_len(args);
    if (t_out_i64 <= 0 || t_out_i64 > std::numeric_limits<int>::max()) return;
    const int t_out = static_cast<int>(t_out_i64);
    std::vector<float> tmp;
    const float* w_k_c = args.weight;
    if (!args.weight_packed) {
        tmp = pack_dw_conv1d_kc(args.weight, args.c_in, args.kernel);
        w_k_c = tmp.data();
    }
    const int nt = (args.n_threads > 1 && t_out >= 16) ? std::min(args.n_threads, t_out) : 1;
    if (nt <= 1) {
        for (int to = 0; to < t_out; ++to) dw_conv1d_step(args, w_k_c, to);
        return;
    }
    tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) {
        team.blocks(t_out, [&](int64_t to) { dw_conv1d_step(args, w_k_c, static_cast<int>(to)); });
    });
}

}  // namespace tona::cpu::ops
