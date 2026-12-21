// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/parakeet/encoder_cpu.h"

#include <cmath>
#include <stdexcept>

#include "cpu/ops/attn.h"
#include "cpu/ops/conv.h"
#include "cpu/ops/gemm_blocked.h"
#include "cpu/ops/gemm_q8.h"
#include "cpu/ops/norm_act.h"

namespace tona::models::audio::parakeet {

namespace {

void pointwise_linear(const float* x, int rows, const TensorInfo& w, float* out, int n_threads) {
    // Conv1d pointwise weights have ggml dims (1, in_c, out_c) in F16 (type=1) or F32 (type=0).
    const int64_t k = (w.dims.size() == 3) ? static_cast<int64_t>(w.dims[1]) : static_cast<int64_t>(w.dims[0]);
    const int64_t n = (w.dims.size() == 3) ? static_cast<int64_t>(w.dims[2]) : static_cast<int64_t>(w.dims[1]);
    if (w.type == 1) {
        cpu::ops::gemm_f16_blocked(cpu::ops::GemmF16Args{x, reinterpret_cast<const uint16_t*>(w.data), nullptr, out,
                                                         rows, k, n, n_threads, false});
    } else if (w.type == 0) {
        cpu::ops::gemm_f32_blocked(cpu::ops::GemmF32Args{x, reinterpret_cast<const float*>(w.data), nullptr, out, rows,
                                                         k, n, n_threads, false});
    } else {
        throw std::runtime_error("parakeet: unsupported pointwise weight tensor type");
    }
}

struct BlockScratch {
    int t_len = 0;
    int d_model = 0;
    int d_ff = 0;
    int n_threads = 1;
    std::vector<float> norm;
    std::vector<float> ffn_mid;
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> p;
    std::vector<float> attn_out;
    std::vector<float> delta;
    std::vector<float> pw1;
    std::vector<float> glu_out;
    std::vector<float> dw_out;
    cpu::ops::Q8Matrix q_act;
    std::vector<cpu::ops::RelPosScratch> relpos_scratch;
};

struct FfnWeightsRef {
    const float* norm_w = nullptr;
    const float* norm_b = nullptr;
    const TensorInfo* l1 = nullptr;
    const TensorInfo* l2 = nullptr;
};

void run_ffn_half(const FfnWeightsRef& fw, float* x, BlockScratch& sc) {
    cpu::ops::layer_norm(x, fw.norm_w, fw.norm_b, sc.norm.data(), sc.t_len, sc.d_model);
    cpu::ops::linear_q8_0(
        cpu::ops::LinearQ8Args{sc.norm.data(), sc.t_len, fw.l1, nullptr, sc.ffn_mid.data(), sc.n_threads, &sc.q_act});
    cpu::ops::silu_inplace(sc.ffn_mid.data(), sc.ffn_mid.size(), sc.n_threads);
    cpu::ops::linear_q8_0(
        cpu::ops::LinearQ8Args{sc.ffn_mid.data(), sc.t_len, fw.l2, nullptr, sc.delta.data(), sc.n_threads, &sc.q_act});
    const size_t total = static_cast<size_t>(sc.t_len) * sc.d_model;
    for (size_t i = 0; i < total; ++i) {
        x[i] += 0.5f * sc.delta[i];
    }
}

void run_attn_subblock(const ParakeetHparams& hp, const ParakeetBlockWeights& blk, const cpu::ops::Q8Matrix& q_pos,
                       float* x, BlockScratch& sc) {
    const int d = sc.d_model;
    const int head_dim = d / hp.n_heads;
    cpu::ops::layer_norm(x, blk.norm_attn_w, blk.norm_attn_b, sc.norm.data(), sc.t_len, d);
    cpu::ops::quantize_f32_to_q8(sc.norm.data(), sc.t_len, d, sc.q_act, sc.n_threads);
    cpu::ops::gemm_q8_0(cpu::ops::GemmQ8Args{&sc.q_act, blk.attn_q, nullptr, sc.q.data(), sc.n_threads, false});
    cpu::ops::gemm_q8_0(cpu::ops::GemmQ8Args{&sc.q_act, blk.attn_k, nullptr, sc.k.data(), sc.n_threads, false});
    cpu::ops::gemm_q8_0(cpu::ops::GemmQ8Args{&sc.q_act, blk.attn_v, nullptr, sc.v.data(), sc.n_threads, false});
    cpu::ops::gemm_q8_0(cpu::ops::GemmQ8Args{&q_pos, blk.attn_pos, nullptr, sc.p.data(), sc.n_threads, false});

    cpu::ops::sdpa_relpos(cpu::ops::RelPosSdpaArgs{sc.q.data(), sc.k.data(), sc.v.data(), sc.p.data(), blk.pos_bias_u,
                                                   blk.pos_bias_v, sc.attn_out.data(), sc.t_len, hp.n_heads, head_dim,
                                                   sc.n_threads, &sc.relpos_scratch});
    cpu::ops::linear_q8_0(cpu::ops::LinearQ8Args{sc.attn_out.data(), sc.t_len, blk.attn_out, nullptr, sc.delta.data(),
                                                 sc.n_threads, &sc.q_act});
    const size_t total = static_cast<size_t>(sc.t_len) * d;
    for (size_t i = 0; i < total; ++i) x[i] += sc.delta[i];
}

void run_conv_subblock(const ParakeetHparams& hp, const ParakeetBlockWeights& blk, float* x, BlockScratch& sc) {
    const int d = sc.d_model;
    cpu::ops::layer_norm(x, blk.norm_conv_w, blk.norm_conv_b, sc.norm.data(), sc.t_len, d);
    pointwise_linear(sc.norm.data(), sc.t_len, *blk.conv_pw1, sc.pw1.data(), sc.n_threads);
    cpu::ops::glu(sc.pw1.data(), sc.glu_out.data(), sc.t_len, d, sc.n_threads);
    const bool dw_packed = !blk.conv_dw_w_packed.empty();
    const float* dw_w = dw_packed ? blk.conv_dw_w_packed.data() : blk.conv_dw_w;
    cpu::ops::dw_conv1d_f32(cpu::ops::Conv1dArgs{sc.glu_out.data(), dw_w, nullptr, sc.dw_out.data(), sc.t_len, d, d,
                                                 hp.conv_kernel, 1, hp.conv_kernel / 2, 1, &blk.conv_bn, sc.n_threads,
                                                 dw_packed});
    cpu::ops::silu_inplace(sc.dw_out.data(), sc.dw_out.size(), sc.n_threads);
    pointwise_linear(sc.dw_out.data(), sc.t_len, *blk.conv_pw2, sc.delta.data(), sc.n_threads);
    const size_t total = static_cast<size_t>(sc.t_len) * d;
    for (size_t i = 0; i < total; ++i) x[i] += sc.delta[i];
}

}  // namespace

std::vector<float> run_subsampler_cpu(const ParakeetHparams& hp, const ParakeetWeights& w,
                                      const dsp::MelSpectrogram& mel, int& t_enc_out, int n_threads) {
    const int c = hp.subsampling_channels;
    const int t0 = mel.n_frames;
    const int f0 = mel.n_mels;
    const int t1 = cpu::ops::conv_s2_out_dim(t0);
    const int f1 = cpu::ops::conv_s2_out_dim(f0);
    const int t2 = cpu::ops::conv_s2_out_dim(t1);
    const int f2 = cpu::ops::conv_s2_out_dim(f1);
    const int t3 = cpu::ops::conv_s2_out_dim(t2);
    const int f3 = cpu::ops::conv_s2_out_dim(f2);
    t_enc_out = t3;
    if (t3 <= 0) return {};

    std::vector<float> b0(static_cast<size_t>(t1) * f1 * c);
    const bool c0_pk = !w.sub_conv0_w_packed.empty();
    cpu::ops::conv2d_3x3_s2_f32(cpu::ops::Conv2dArgs{mel.data.data(),
                                                     c0_pk ? w.sub_conv0_w_packed.data() : w.sub_conv0_w, w.sub_conv0_b,
                                                     b0.data(), t0, f0, 1, c, true, n_threads, c0_pk});

    std::vector<float> b1(static_cast<size_t>(t2) * f2 * c);
    const bool c2_pk = !w.sub_conv2_w_packed.empty();
    cpu::ops::dw_conv2d_3x3_s2_f32(cpu::ops::Conv2dArgs{b0.data(), c2_pk ? w.sub_conv2_w_packed.data() : w.sub_conv2_w,
                                                        w.sub_conv2_b, b1.data(), t1, f1, c, c, false, n_threads,
                                                        c2_pk});
    b0.clear();

    std::vector<float> b2(static_cast<size_t>(t2) * f2 * c);
    cpu::ops::pw_conv2d_1x1_f32(
        cpu::ops::Conv2dArgs{b1.data(), w.sub_conv3_w, w.sub_conv3_b, b2.data(), t2, f2, c, c, true, n_threads});
    b1.clear();

    std::vector<float> b3(static_cast<size_t>(t3) * f3 * c);
    const bool c5_pk = !w.sub_conv5_w_packed.empty();
    cpu::ops::dw_conv2d_3x3_s2_f32(cpu::ops::Conv2dArgs{b2.data(), c5_pk ? w.sub_conv5_w_packed.data() : w.sub_conv5_w,
                                                        w.sub_conv5_b, b3.data(), t2, f2, c, c, false, n_threads,
                                                        c5_pk});
    b2.clear();

    std::vector<float> b4(static_cast<size_t>(t3) * f3 * c);
    cpu::ops::pw_conv2d_1x1_f32(
        cpu::ops::Conv2dArgs{b3.data(), w.sub_conv6_w, w.sub_conv6_b, b4.data(), t3, f3, c, c, true, n_threads});
    b3.clear();

    // Reorder NHWC [t3, f3, c] -> NeMo flattened [t3, c * f3] (channel-major, frequency contiguous).
    const int flat_dim = c * f3;
    std::vector<float> flat(static_cast<size_t>(t3) * flat_dim);
    for (int t = 0; t < t3; ++t) {
        for (int ch = 0; ch < c; ++ch) {
            float* dst = flat.data() + static_cast<size_t>(t) * flat_dim + static_cast<size_t>(ch) * f3;
            for (int f = 0; f < f3; ++f) {
                dst[f] = b4[(static_cast<size_t>(t) * f3 + f) * c + ch];
            }
        }
    }

    std::vector<float> out(static_cast<size_t>(t3) * hp.d_model);
    cpu::ops::linear_q8_0(flat.data(), t3, *w.sub_out_w, w.sub_out_b, out.data(), n_threads);
    if (hp.xscaling) {
        const float scale = std::sqrt(static_cast<float>(hp.d_model));
        for (float& v : out) v *= scale;
    }
    return out;
}

std::vector<float> run_encoder_cpu(const ParakeetHparams& hp, const ParakeetWeights& w, const dsp::MelSpectrogram& mel,
                                   int& t_enc_out, int n_threads) {
    std::vector<float> x = run_subsampler_cpu(hp, w, mel, t_enc_out, n_threads);
    if (t_enc_out <= 0) return x;

    const int t = t_enc_out;
    const int d = hp.d_model;
    const int pos_len = 2 * t - 1;
    const size_t td = static_cast<size_t>(t) * d;

    std::vector<float> pos_emb(static_cast<size_t>(pos_len) * d);
    cpu::ops::rel_pos_sinusoidal(t, d, pos_emb.data());
    cpu::ops::Q8Matrix q_pos;
    cpu::ops::quantize_f32_to_q8(pos_emb.data(), pos_len, d, q_pos, n_threads);

    BlockScratch sc;
    sc.t_len = t;
    sc.d_model = d;
    sc.d_ff = hp.d_ff;
    sc.n_threads = n_threads;
    sc.norm.resize(td);
    sc.ffn_mid.resize(static_cast<size_t>(t) * hp.d_ff);
    sc.q.resize(td);
    sc.k.resize(td);
    sc.v.resize(td);
    sc.p.resize(static_cast<size_t>(pos_len) * d);
    sc.attn_out.resize(td);
    sc.delta.resize(td);
    sc.pw1.resize(td * 2);
    sc.glu_out.resize(td);
    sc.dw_out.resize(td);

    for (const auto& blk : w.blocks) {
        run_ffn_half(FfnWeightsRef{blk.norm_ff1_w, blk.norm_ff1_b, blk.ff1_l1, blk.ff1_l2}, x.data(), sc);
        run_attn_subblock(hp, blk, q_pos, x.data(), sc);
        run_conv_subblock(hp, blk, x.data(), sc);
        run_ffn_half(FfnWeightsRef{blk.norm_ff2_w, blk.norm_ff2_b, blk.ff2_l1, blk.ff2_l2}, x.data(), sc);
        cpu::ops::layer_norm(x.data(), blk.norm_out_w, blk.norm_out_b, sc.norm.data(), t, d);
        x.swap(sc.norm);
    }
    return x;
}

}  // namespace tona::models::audio::parakeet
