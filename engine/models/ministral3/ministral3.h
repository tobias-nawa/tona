// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Model description for mistral3 (Ministral 3 14B Instruct 2512): 40-layer pure dense GQA transformer with SwiGLU FFN,
// RMSNorm, YaRN RoPE (NORM interleaved pairs, factor 16, orig_ctx 16384, theta 1e9, beta_fast 32, beta_slow 1,
// mscale = 1.0) and Llama-4-style attention temperature scaling (1 + beta * log(1 + floor(pos / orig_ctx))).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <string>
#include <vector>

#include "models/binder.h"
#include "models/model_base.h"

namespace tona {

struct Mistral3Hparams {
    uint32_t n_layer = 0;         // 40
    uint32_t d = 0;               // 5120
    uint32_t d_ff = 0;            // 16384
    uint32_t n_head = 0;          // 32
    uint32_t n_head_kv = 0;       // 8
    uint32_t head_dim = 0;        // 128
    uint32_t n_rot = 0;           // 128 (NORM interleaved pairs)
    uint32_t vocab = 0;           // 131072
    uint32_t native_context = 0;  // 262144
    float rms_eps = 1e-5f;
    float rope_base = 1e9f;
    float rope_factor = 1.0f;      // 16.0 (YaRN)
    uint32_t yarn_orig_ctx = 0;    // 16384
    float yarn_beta_fast = 32.0f;  // 32.0
    float yarn_beta_slow = 1.0f;   // 1.0
    float attn_temp_scale = 0.0f;  // 0.1 (llama_4_scaling beta)

    // Precompute the n_rot / 2 YaRN inverse frequencies (base^(-2i/n_rot) * ramp_mul[i]).
    std::vector<double> yarn_inv_freqs() const {
        const uint32_t half = n_rot / 2;
        std::vector<double> inv(half, 1.0);
        const bool yarn = rope_factor > 1.0f && yarn_orig_ctx > 0;
        double low = 0.0, high = 0.0;
        if (yarn) {
            auto corr = [&](double rot) {
                return (double)n_rot * std::log((double)yarn_orig_ctx / (rot * 2.0 * std::numbers::pi)) /
                       (2.0 * std::log((double)rope_base));
            };
            low = std::max(std::floor(corr(yarn_beta_fast)), 0.0);
            high = std::min(std::ceil(corr(yarn_beta_slow)), (double)(n_rot - 1));
            if (low == high) high += 0.001;
        }
        for (uint32_t i = 0; i < half; ++i) {
            double f = std::pow((double)rope_base, -2.0 * (double)i / (double)n_rot);
            if (yarn) {
                const double ramp = std::clamp(((double)i - low) / (high - low), 0.0, 1.0);
                f *= ((1.0 / (double)rope_factor) * ramp + (1.0 - ramp));
            }
            inv[i] = f;
        }
        return inv;
    }

    // Llama-4-style query temperature scaling: 1 + beta * log(1 + floor(pos / orig_ctx)).
    float llama4_attn_scale(int64_t pos) const {
        if (attn_temp_scale <= 0.0f || yarn_orig_ctx == 0 || pos < (int64_t)yarn_orig_ctx) return 1.0f;
        const double blk = std::floor((double)pos / (double)yarn_orig_ctx);
        return static_cast<float>(1.0 + (double)attn_temp_scale * std::log(1.0 + blk));
    }
};

struct Mistral3Layer {
    T attn_norm = nullptr;
    T attn_q = nullptr, attn_k = nullptr, attn_v = nullptr, attn_output = nullptr;
    T ffn_norm = nullptr;
    T ffn_gate = nullptr, ffn_up = nullptr, ffn_down = nullptr;
};

class Mistral3Model final : public ModelBase {
public:
    static constexpr ArchId ARCH = ArchId::Mistral3;

    explicit Mistral3Model(const std::string& path) : Mistral3Model(Gguf(path)) {}
    explicit Mistral3Model(Gguf&& gguf);

    const Mistral3Hparams& hp() const { return hp_; }
    const std::vector<Mistral3Layer>& layers() const { return layers_; }
    T tok_embd() const { return tok_embd_; }
    T output_norm() const { return output_norm_; }
    T output() const { return output_; }

    WeightPlan plan() const override;
    MoeShape moe_shape() const override;
    const MoeWeights& moe_weights(uint32_t) const override;
    uint32_t n_blocks() const override { return hp_.n_layer; }
    int moe_ordinal(uint32_t) const override { return -1; }
    bool has_kv(uint32_t) const override { return true; }
    T embedding_table() const override { return tok_embd_; }
    T lm_head() const override { return output_; }
    ChatFamily chat_family() const override { return ChatFamily::Mistral3; }
    MtpSource mtp_source() const override { return MtpSource::None; }
    void fingerprint(Hasher& h) const override;
    std::string describe() const override;

private:
    Mistral3Hparams hp_;
    std::vector<Mistral3Layer> layers_;
    T tok_embd_ = nullptr, output_norm_ = nullptr, output_ = nullptr;
};

}  // namespace tona
