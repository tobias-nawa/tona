// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/parakeet/tdt_decode.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "cpu/ops/gemm_q8.h"
#include "gguf/quant.h"

namespace tona::models::audio::parakeet {

namespace {

inline float sigmoid_f32(float x) { return 1.0f / (1.0f + std::exp(-x)); }

struct PredictorState {
    int hidden = 0;
    int n_layers = 0;
    std::vector<std::vector<float>> h;
    std::vector<std::vector<float>> c;
    std::vector<float> embed_row;
    std::vector<float> gates;
    std::vector<float> pred_proj;

    void init(int n_l, int hid, int joint_hid) {
        n_layers = n_l;
        hidden = hid;
        h.assign(static_cast<size_t>(n_l), std::vector<float>(static_cast<size_t>(hid), 0.0f));
        c.assign(static_cast<size_t>(n_l), std::vector<float>(static_cast<size_t>(hid), 0.0f));
        embed_row.resize(static_cast<size_t>(hid), 0.0f);
        gates.resize(static_cast<size_t>(hid) * 4, 0.0f);
        pred_proj.resize(static_cast<size_t>(joint_hid), 0.0f);
    }
};

void lookup_embed_row(const TensorInfo& embed, int token_id, float* dst, int dim) {
    if (embed.dims.size() < 2 || token_id < 0 || static_cast<uint64_t>(token_id) >= embed.dims[1]) {
        throw std::out_of_range("parakeet: predictor token_id out of embedding bounds");
    }
    const int64_t row_bytes = type_row_bytes(embed.type, dim);
    const uint8_t* src = embed.data + static_cast<int64_t>(token_id) * row_bytes;
    dequantize_row(embed.type, src, dst, dim);
}

void predictor_step(const ParakeetWeights& w, int token_id, PredictorState& st, int n_threads) {
    const int hid = st.hidden;
    lookup_embed_row(*w.pred_embed, token_id, st.embed_row.data(), hid);
    const float* layer_in = st.embed_row.data();
    cpu::ops::Q8Matrix qx;
    cpu::ops::Q8Matrix qh;
    for (int l = 0; l < st.n_layers; ++l) {
        const auto& lw = w.lstm[static_cast<size_t>(l)];
        auto& hl = st.h[static_cast<size_t>(l)];
        auto& cl = st.c[static_cast<size_t>(l)];
        cpu::ops::quantize_f32_to_q8(layer_in, 1, hid, qx, 1);
        cpu::ops::gemm_q8_0(cpu::ops::GemmQ8Args{&qx, lw.wx, lw.bias, st.gates.data(), n_threads, false});
        cpu::ops::quantize_f32_to_q8(hl.data(), 1, hid, qh, 1);
        cpu::ops::gemm_q8_0(cpu::ops::GemmQ8Args{&qh, lw.wh, nullptr, st.gates.data(), n_threads, true});

        // PyTorch nn.LSTM gate order: i, f, g, o.
        const float* gi = st.gates.data();
        const float* gf = gi + hid;
        const float* gg = gf + hid;
        const float* go = gg + hid;
        for (int j = 0; j < hid; ++j) {
            const float i_g = sigmoid_f32(gi[j]);
            const float f_g = sigmoid_f32(gf[j]);
            const float g_g = std::tanh(gg[j]);
            const float o_g = sigmoid_f32(go[j]);
            const float c_new = f_g * cl[static_cast<size_t>(j)] + i_g * g_g;
            cl[static_cast<size_t>(j)] = c_new;
            hl[static_cast<size_t>(j)] = o_g * std::tanh(c_new);
        }
        layer_in = hl.data();
    }
    cpu::ops::linear_q8_0(
        cpu::ops::LinearQ8Args{layer_in, 1, w.joint_pred_w, w.joint_pred_b, st.pred_proj.data(), n_threads, &qx});
}

int argmax_range(const float* data, int n) {
    int best = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n; ++i) {
        if (data[i] > best_v) {
            best_v = data[i];
            best = i;
        }
    }
    return best;
}

}  // namespace

std::vector<dsp::TimedToken> run_tdt_decode(const ParakeetHparams& hp, const ParakeetWeights& w, const float* enc_out,
                                            int t_enc, int n_threads) {
    if (t_enc <= 0) return {};
    const int jh = hp.joint_hidden;
    const int n_tok = hp.pred_vocab;
    const int n_dur = static_cast<int>(hp.durations.size());
    const int joint_out_dim = static_cast<int>(w.joint_out_w->dims[1]);
    if (joint_out_dim < n_tok + n_dur) {
        throw std::runtime_error("parakeet: joint.out width smaller than vocab + durations");
    }

    // Precompute encoder joint projection across all time frames in one GEMM.
    std::vector<float> enc_proj(static_cast<size_t>(t_enc) * static_cast<size_t>(jh));
    cpu::ops::linear_q8_0(enc_out, t_enc, *w.joint_enc_w, w.joint_enc_b, enc_proj.data(), n_threads);

    PredictorState pred;
    pred.init(hp.pred_layers, hp.pred_hidden, jh);
    predictor_step(w, hp.blank_id, pred, n_threads);

    std::vector<float> joint_h(static_cast<size_t>(jh));
    std::vector<float> logits(static_cast<size_t>(joint_out_dim));
    cpu::ops::Q8Matrix q_joint;
    std::vector<dsp::TimedToken> out;

    const int64_t t_enc64 = static_cast<int64_t>(t_enc);
    const int64_t max_total_symbols = hp.global_symbol_budget ? (t_enc64 * static_cast<int64_t>(hp.max_symbols))
                                                              : std::numeric_limits<int64_t>::max();
    int64_t t = 0;
    int symbols_on_frame = 0;
    int64_t total_symbols = 0;

    while (t < t_enc64 && total_symbols < max_total_symbols) {
        const float* ep = enc_proj.data() + static_cast<size_t>(t) * static_cast<size_t>(jh);
        for (int i = 0; i < jh; ++i) {
            const float sum = ep[i] + pred.pred_proj[static_cast<size_t>(i)];
            joint_h[static_cast<size_t>(i)] = (sum > 0.0f) ? sum : 0.0f;
        }
        cpu::ops::quantize_f32_to_q8(joint_h.data(), 1, jh, q_joint, 1);
        cpu::ops::gemm_q8_0(
            cpu::ops::GemmQ8Args{&q_joint, w.joint_out_w, w.joint_out_b, logits.data(), n_threads, false});

        const int tok = argmax_range(logits.data(), n_tok);
        const int dur_idx = (n_dur > 0) ? argmax_range(logits.data() + n_tok, n_dur) : 0;
        const int64_t dur = (n_dur > 0) ? static_cast<int64_t>(hp.durations[static_cast<size_t>(dur_idx)]) : 1;

        if (tok == hp.blank_id) {
            t += std::max<int64_t>(1, dur);
            symbols_on_frame = 0;
            continue;
        }
        const int64_t end_frame = std::min<int64_t>(t + std::max<int64_t>(1, dur), std::numeric_limits<int32_t>::max());
        out.push_back(dsp::TimedToken{tok, static_cast<int32_t>(t), static_cast<int32_t>(end_frame)});
        predictor_step(w, tok, pred, n_threads);
        ++total_symbols;

        if (dur > 0) {
            t += dur;
            symbols_on_frame = 0;
        } else {
            ++symbols_on_frame;
            if (symbols_on_frame >= hp.max_symbols) {
                ++t;
                symbols_on_frame = 0;
            }
        }
    }
    return out;
}

}  // namespace tona::models::audio::parakeet
