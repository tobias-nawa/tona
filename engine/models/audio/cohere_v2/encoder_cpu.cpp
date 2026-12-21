// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/cohere_v2/encoder_cpu.h"

#include <algorithm>
#include <stdexcept>

#include "cpu/ops/attn.h"
#include "cpu/ops/conv.h"
#include "cpu/ops/gemm_blocked.h"
#include "cpu/ops/gemm_q8.h"
#include "cpu/ops/norm_act.h"

namespace tona::models::audio::cohere_v2 {

namespace {

struct LinearRun {
    int n_threads = 1;
    cpu::ops::Q8Matrix* q_scratch = nullptr;
};

void linear_tensor(const float* x, int rows, const TensorInfo& w, const float* bias, float* out, LinearRun run) {
    if (w.type == 8) {
        cpu::ops::linear_q8_0(cpu::ops::LinearQ8Args{x, rows, &w, bias, out, run.n_threads, run.q_scratch});
    } else if (w.type == 0) {
        const int64_t k = static_cast<int64_t>(w.dims[0]);
        const int64_t n = static_cast<int64_t>(w.dims[1]);
        cpu::ops::gemm_f32_blocked(cpu::ops::GemmF32Args{x, reinterpret_cast<const float*>(w.data), bias, out, rows, k,
                                                         n, run.n_threads, false});
    } else if (w.type == 1) {
        const int64_t k = static_cast<int64_t>(w.dims[0]);
        const int64_t n = static_cast<int64_t>(w.dims[1]);
        cpu::ops::gemm_f16_blocked(cpu::ops::GemmF16Args{x, reinterpret_cast<const uint16_t*>(w.data), bias, out, rows,
                                                         k, n, run.n_threads, false});
    } else {
        throw std::runtime_error("cohere_v2: unsupported weight tensor type for linear projection");
    }
}

struct PrequantInput {
    const cpu::ops::Q8Matrix* q_act = nullptr;
    const float* x_f32 = nullptr;
    int rows = 0;
    int n_threads = 1;
};

void linear_prequant(const PrequantInput& in, const TensorInfo& w, const float* bias, float* out) {
    if (w.type == 8) {
        cpu::ops::gemm_q8_0(cpu::ops::GemmQ8Args{in.q_act, &w, bias, out, in.n_threads, false});
    } else {
        linear_tensor(in.x_f32, in.rows, w, bias, out, LinearRun{in.n_threads, nullptr});
    }
}

struct EncScratch {
    int t_len = 0;
    int d_model = 0;
    int d_ff = 0;
    int n_threads = 1;
    std::vector<float> norm;
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> attn_out;
    std::vector<float> delta;
    std::vector<float> pw1;
    std::vector<float> glu_out;
    std::vector<float> dw_out;
    cpu::ops::Q8Matrix q_act;
    std::vector<cpu::ops::SdpaScratch> sdpa_scratch;
};

struct SwigluFfnRef {
    const float* norm_w = nullptr;
    const TensorInfo* gate_w = nullptr;
    const float* gate_b = nullptr;
    const TensorInfo* up_w = nullptr;
    const float* up_b = nullptr;
    const TensorInfo* down_w = nullptr;
    const float* down_b = nullptr;
};

void run_ffn_half(const CohereHparams& hp, const SwigluFfnRef& fw, float* x, EncScratch& sc) {
    cpu::ops::rms_norm(x, fw.norm_w, sc.norm.data(), sc.t_len, sc.d_model, hp.enc_rms_eps);
    if (fw.gate_w->type == 8 || fw.up_w->type == 8) {
        cpu::ops::quantize_f32_to_q8(sc.norm.data(), sc.t_len, sc.d_model, sc.q_act, sc.n_threads);
    }
    const PrequantInput pq{&sc.q_act, sc.norm.data(), sc.t_len, sc.n_threads};
    linear_prequant(pq, *fw.gate_w, fw.gate_b, sc.gate.data());
    linear_prequant(pq, *fw.up_w, fw.up_b, sc.up.data());
    cpu::ops::swiglu(sc.gate.data(), sc.up.data(), sc.gate.data(), sc.gate.size());
    linear_tensor(sc.gate.data(), sc.t_len, *fw.down_w, fw.down_b, sc.delta.data(), LinearRun{sc.n_threads, &sc.q_act});

    const size_t total = static_cast<size_t>(sc.t_len) * sc.d_model;
    const float scale = hp.ffn_residual_scale;
    for (size_t i = 0; i < total; ++i) {
        x[i] += scale * sc.delta[i];
    }
}

void run_attn_subblock(const CohereHparams& hp, const CohereEncBlockWeights& blk, float* x, EncScratch& sc) {
    const int t = sc.t_len;
    const int d = sc.d_model;
    const int n_heads = hp.enc_n_heads;
    const int head_dim = hp.enc_head_dim;

    cpu::ops::rms_norm(x, blk.norm_attn_w, sc.norm.data(), t, d, hp.enc_rms_eps);
    if (blk.attn_q->type == 8 || blk.attn_k->type == 8 || blk.attn_v->type == 8) {
        cpu::ops::quantize_f32_to_q8(sc.norm.data(), t, d, sc.q_act, sc.n_threads);
    }
    const PrequantInput pq{&sc.q_act, sc.norm.data(), t, sc.n_threads};
    linear_prequant(pq, *blk.attn_q, nullptr, sc.q.data());
    linear_prequant(pq, *blk.attn_k, nullptr, sc.k.data());
    linear_prequant(pq, *blk.attn_v, nullptr, sc.v.data());

    cpu::ops::rms_norm(sc.q.data(), blk.attn_q_norm, sc.q.data(), t * n_heads, head_dim, hp.enc_rms_eps);
    cpu::ops::rms_norm(sc.k.data(), blk.attn_k_norm, sc.k.data(), t * n_heads, head_dim, hp.enc_rms_eps);
    cpu::ops::rope_neox_inplace(cpu::ops::RopeNeoxArgs{sc.q.data(), t, n_heads, head_dim, 0, hp.enc_rope_theta});
    cpu::ops::rope_neox_inplace(cpu::ops::RopeNeoxArgs{sc.k.data(), t, n_heads, head_dim, 0, hp.enc_rope_theta});

    cpu::ops::sdpa_bidirectional(cpu::ops::SdpaArgs{sc.q.data(), sc.k.data(), sc.v.data(), sc.attn_out.data(), t, t,
                                                    n_heads, n_heads, head_dim, 0, sc.n_threads, &sc.sdpa_scratch});
    linear_tensor(sc.attn_out.data(), t, *blk.attn_out, blk.attn_out_b, sc.delta.data(),
                  LinearRun{sc.n_threads, &sc.q_act});

    const size_t total = static_cast<size_t>(t) * d;
    for (size_t i = 0; i < total; ++i) x[i] += sc.delta[i];
}

void run_conv_subblock(const CohereHparams& hp, const CohereEncBlockWeights& blk, float* x, EncScratch& sc) {
    const int t = sc.t_len;
    const int d = sc.d_model;
    cpu::ops::rms_norm(x, blk.norm_conv_w, sc.norm.data(), t, d, hp.enc_rms_eps);
    linear_tensor(sc.norm.data(), t, *blk.conv_pw1, blk.conv_pw1_b, sc.pw1.data(), LinearRun{sc.n_threads, &sc.q_act});
    cpu::ops::glu(sc.pw1.data(), sc.glu_out.data(), t, d, sc.n_threads);
    const bool dw_pk = !blk.conv_dw_w_packed.empty();
    cpu::ops::dw_conv1d_f32(cpu::ops::Conv1dArgs{sc.glu_out.data(), dw_pk ? blk.conv_dw_w_packed.data() : blk.conv_dw_w,
                                                 blk.conv_dw_b, sc.dw_out.data(), t, d, d, hp.conv_kernel, 1,
                                                 hp.conv_kernel / 2, 1, &blk.conv_bn, sc.n_threads, dw_pk});
    cpu::ops::silu_inplace(sc.dw_out.data(), sc.dw_out.size(), sc.n_threads);
    linear_tensor(sc.dw_out.data(), t, *blk.conv_pw2, blk.conv_pw2_b, sc.delta.data(),
                  LinearRun{sc.n_threads, &sc.q_act});

    const size_t total = static_cast<size_t>(t) * d;
    for (size_t i = 0; i < total; ++i) x[i] += sc.delta[i];
}

}  // namespace

std::vector<float> run_subsampler_cpu(const CohereHparams& hp, const CohereWeights& w, const dsp::MelSpectrogram& mel,
                                      int& t_enc_out, int n_threads) {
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
                                                     b0.data(), t0, f0, 1, c, false, n_threads, c0_pk});
    cpu::ops::silu_inplace(b0.data(), b0.size(), n_threads);

    std::vector<float> b1(static_cast<size_t>(t2) * f2 * c);
    const bool c2_pk = !w.sub_conv2_w_packed.empty();
    cpu::ops::dw_conv2d_3x3_s2_f32(cpu::ops::Conv2dArgs{b0.data(), c2_pk ? w.sub_conv2_w_packed.data() : w.sub_conv2_w,
                                                        w.sub_conv2_b, b1.data(), t1, f1, c, c, false, n_threads,
                                                        c2_pk});
    b0.clear();

    std::vector<float> b2(static_cast<size_t>(t2) * f2 * c);
    cpu::ops::pw_conv2d_1x1_f32(
        cpu::ops::Conv2dArgs{b1.data(), w.sub_conv3_w, w.sub_conv3_b, b2.data(), t2, f2, c, c, false, n_threads});
    cpu::ops::silu_inplace(b2.data(), b2.size(), n_threads);
    b1.clear();

    std::vector<float> b3(static_cast<size_t>(t3) * f3 * c);
    const bool c5_pk = !w.sub_conv5_w_packed.empty();
    cpu::ops::dw_conv2d_3x3_s2_f32(cpu::ops::Conv2dArgs{b2.data(), c5_pk ? w.sub_conv5_w_packed.data() : w.sub_conv5_w,
                                                        w.sub_conv5_b, b3.data(), t2, f2, c, c, false, n_threads,
                                                        c5_pk});
    b2.clear();

    std::vector<float> b4(static_cast<size_t>(t3) * f3 * c);
    cpu::ops::pw_conv2d_1x1_f32(
        cpu::ops::Conv2dArgs{b3.data(), w.sub_conv6_w, w.sub_conv6_b, b4.data(), t3, f3, c, c, false, n_threads});
    cpu::ops::silu_inplace(b4.data(), b4.size(), n_threads);
    b3.clear();

    // Flatten NHWC [t3, f3, c] -> NeMo channel-major [t3, c * f3].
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

    std::vector<float> out(static_cast<size_t>(t3) * hp.enc_d_model);
    linear_tensor(flat.data(), t3, *w.sub_out_w, w.sub_out_b, out.data(), LinearRun{n_threads, nullptr});
    return out;
}

EncoderOutput run_encoder_cpu(const CohereHparams& hp, const CohereWeights& w, const dsp::MelSpectrogram& mel,
                              bool capture_timestamps, int n_threads) {
    EncoderOutput result;
    std::vector<float> x = run_subsampler_cpu(hp, w, mel, result.t_enc, n_threads);
    if (result.t_enc <= 0) return result;

    const int t = result.t_enc;
    const int d = hp.enc_d_model;
    const size_t td = static_cast<size_t>(t) * d;

    EncScratch sc;
    sc.t_len = t;
    sc.d_model = d;
    sc.d_ff = hp.enc_d_ff;
    sc.n_threads = n_threads;
    sc.norm.resize(td);
    sc.gate.resize(static_cast<size_t>(t) * hp.enc_d_ff);
    sc.up.resize(static_cast<size_t>(t) * hp.enc_d_ff);
    sc.q.resize(td);
    sc.k.resize(td);
    sc.v.resize(td);
    sc.attn_out.resize(td);
    sc.delta.resize(td);
    sc.pw1.resize(td * 2);
    sc.glu_out.resize(td);
    sc.dw_out.resize(td);

    for (int layer = 0; layer < static_cast<int>(w.enc_blocks.size()); ++layer) {
        const auto& blk = w.enc_blocks[static_cast<size_t>(layer)];
        run_ffn_half(hp,
                     SwigluFfnRef{blk.norm_ff1_w, blk.ff1_gate_w, blk.ff1_gate_b, blk.ff1_up_w, blk.ff1_up_b,
                                  blk.ff1_down_w, blk.ff1_down_b},
                     x.data(), sc);
        run_attn_subblock(hp, blk, x.data(), sc);
        run_conv_subblock(hp, blk, x.data(), sc);
        run_ffn_half(hp,
                     SwigluFfnRef{blk.norm_ff2_w, blk.ff2_gate_w, blk.ff2_gate_b, blk.ff2_up_w, blk.ff2_up_b,
                                  blk.ff2_down_w, blk.ff2_down_b},
                     x.data(), sc);

        if (capture_timestamps && hp.has_ctc && layer == hp.ts_ctc_layer) {
            result.ctc_hidden = x;
        }
        if (capture_timestamps && hp.has_boundary && layer == hp.ts_boundary_layer) {
            result.boundary_hidden = x;
        }
    }

    cpu::ops::rms_norm(x.data(), w.enc_final_norm_w, sc.norm.data(), t, d, hp.enc_rms_eps);
    result.enc_proj.resize(static_cast<size_t>(t) * hp.dec_d_model);
    linear_tensor(sc.norm.data(), t, *w.enc_dec_proj_w, nullptr, result.enc_proj.data(), LinearRun{n_threads, nullptr});
    return result;
}

}  // namespace tona::models::audio::cohere_v2
