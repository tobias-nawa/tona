// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Cohere Transcribe 2.0 (RoPE/QK-Norm Conformer + GQA Transformer decoder + CTC/boundary timestamps) model loader.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gguf/gguf.h"
#include "models/audio/ops/conv.h"
#include "models/audio/registry.h"

namespace tona::models::audio::cohere_v2 {

struct CohereHparams {
    // Frontend
    int sample_rate = 16000;
    int n_fft = 512;
    int win_length = 400;
    int hop_length = 160;
    int n_mels = 128;
    float pre_emphasis = 0.97f;
    float f_min = 0.0f;
    float f_max = 8000.0f;
    float log_zero_guard = 5.960464477539063e-08f;
    float normalize_eps = 1e-5f;

    // Encoder
    int enc_n_layers = 48;
    int enc_d_model = 1280;
    int enc_n_heads = 8;
    int enc_head_dim = 160;
    int enc_d_ff = 3840;
    float ffn_residual_scale = 0.5f;
    float enc_rms_eps = 2.44140625e-10f;
    float enc_rope_theta = 10000.0f;
    int conv_kernel = 9;
    float conv_bn_eps = 1e-5f;
    int subsampling_factor = 8;
    int subsampling_channels = 256;

    // Decoder
    int dec_n_layers = 8;
    int dec_d_model = 1024;
    int dec_n_heads = 8;
    int dec_n_kv_heads = 4;
    int dec_head_dim = 128;
    int dec_cross_n_heads = 8;
    int dec_d_ff = 3072;
    float dec_rms_eps = 2.44140625e-10f;
    float dec_rope_theta = 10000.0f;
    int vocab_size = 16384;
    int32_t eos_token_id = 3;
    int32_t unk_token_id = 0;
    int max_length = 512;

    // Prompt and languages
    std::vector<int32_t> prefix_token_ids = {13764, 7, 4, 5};
    std::unordered_map<std::string, int32_t> language_to_id;
    std::unordered_map<int32_t, std::string> id_to_language;
    int32_t auto_language_token_id = 21;
    int32_t default_style_token_id = 221;
    std::unordered_set<std::string> no_space_languages = {"ja", "zh"};

    // Energy-guided chunker
    float max_audio_clip_s = 35.0f;
    float overlap_s = 5.0f;
    int energy_window_samples = 1600;

    // Timestamps (CTC layer tap + 10 ms boundary head)
    bool has_ctc = false;
    int ts_ctc_layer = 8;
    int ts_ctc_n_classes = 14965;
    int32_t ts_ctc_blank_id = 14964;

    bool has_boundary = false;
    int ts_boundary_layer = 24;
    int ts_boundary_hidden = 256;
    int ts_boundary_kernel = 5;
    std::vector<int> ts_boundary_dilations = {1, 2, 4, 8};
    int ts_boundary_mel_kernel = 5;
    int ts_boundary_gn_groups = 1;
    float ts_boundary_gn_eps = 1e-5f;
    int ts_subsampling_factor = 8;
    int ts_window_frames = 48;
    float ts_penalty = 0.05f;
    int ts_min_duration_frames = 6;
};

struct CohereEncBlockWeights {
    const float* norm_ff1_w = nullptr;
    const TensorInfo* ff1_gate_w = nullptr;
    const float* ff1_gate_b = nullptr;
    const TensorInfo* ff1_up_w = nullptr;
    const float* ff1_up_b = nullptr;
    const TensorInfo* ff1_down_w = nullptr;
    const float* ff1_down_b = nullptr;

    const float* norm_attn_w = nullptr;
    const TensorInfo* attn_q = nullptr;
    const TensorInfo* attn_k = nullptr;
    const TensorInfo* attn_v = nullptr;
    const TensorInfo* attn_out = nullptr;
    const float* attn_out_b = nullptr;
    const float* attn_q_norm = nullptr;
    const float* attn_k_norm = nullptr;

    const float* norm_conv_w = nullptr;
    const TensorInfo* conv_pw1 = nullptr;
    const float* conv_pw1_b = nullptr;
    const float* conv_dw_w = nullptr;
    std::vector<float> conv_dw_w_packed;
    const float* conv_dw_b = nullptr;
    ops::FoldedBatchNorm1d conv_bn;
    const TensorInfo* conv_pw2 = nullptr;
    const float* conv_pw2_b = nullptr;

    const float* norm_ff2_w = nullptr;
    const TensorInfo* ff2_gate_w = nullptr;
    const float* ff2_gate_b = nullptr;
    const TensorInfo* ff2_up_w = nullptr;
    const float* ff2_up_b = nullptr;
    const TensorInfo* ff2_down_w = nullptr;
    const float* ff2_down_b = nullptr;
};

struct CohereDecBlockWeights {
    const float* norm_self_w = nullptr;
    const TensorInfo* self_q = nullptr;
    const TensorInfo* self_k = nullptr;
    const TensorInfo* self_v = nullptr;
    const TensorInfo* self_out = nullptr;
    const float* self_q_norm = nullptr;
    const float* self_k_norm = nullptr;

    const float* norm_cross_w = nullptr;
    const TensorInfo* cross_q = nullptr;
    const TensorInfo* cross_k = nullptr;
    const TensorInfo* cross_v = nullptr;
    const TensorInfo* cross_out = nullptr;
    const float* cross_q_norm = nullptr;
    const float* cross_k_norm = nullptr;

    const float* norm_ff_w = nullptr;
    const TensorInfo* ff_gate = nullptr;
    const TensorInfo* ff_up = nullptr;
    const TensorInfo* ff_down = nullptr;
};

struct CohereBoundaryBlockWeights {
    const float* norm_w = nullptr;
    const float* norm_b = nullptr;
    const float* conv_w = nullptr;
    std::vector<float> conv_w_packed;
    const float* conv_b = nullptr;
    const float* pw_w = nullptr;
    const float* pw_b = nullptr;
};

struct CohereWeights {
    // 8x depthwise-separable Conv2D subsampler
    const float* sub_conv0_w = nullptr;
    std::vector<float> sub_conv0_w_packed;
    const float* sub_conv0_b = nullptr;
    const float* sub_conv2_w = nullptr;
    std::vector<float> sub_conv2_w_packed;
    const float* sub_conv2_b = nullptr;
    const float* sub_conv3_w = nullptr;
    const float* sub_conv3_b = nullptr;
    const float* sub_conv5_w = nullptr;
    std::vector<float> sub_conv5_w_packed;
    const float* sub_conv5_b = nullptr;
    const float* sub_conv6_w = nullptr;
    const float* sub_conv6_b = nullptr;
    const TensorInfo* sub_out_w = nullptr;
    const float* sub_out_b = nullptr;

    std::vector<CohereEncBlockWeights> enc_blocks;
    const float* enc_final_norm_w = nullptr;
    const TensorInfo* enc_dec_proj_w = nullptr;

    const TensorInfo* dec_embed_w = nullptr;
    std::vector<CohereDecBlockWeights> dec_blocks;
    const float* dec_final_norm_w = nullptr;

    // Layer-8 CTC timestamp head
    const float* ctc_w = nullptr;
    const float* ctc_b = nullptr;
    std::vector<int32_t> ctc_token_to_label;

    // Layer-24 10 ms boundary head
    const float* bnd_enc_proj_w = nullptr;
    const float* bnd_enc_proj_b = nullptr;
    const float* bnd_subframe_emb = nullptr;
    const float* bnd_mel_proj_w = nullptr;
    std::vector<float> bnd_mel_proj_w_packed;
    const float* bnd_mel_proj_b = nullptr;
    std::vector<CohereBoundaryBlockWeights> bnd_blocks;
    const float* bnd_cls_w = nullptr;
    const float* bnd_cls_b = nullptr;

    // Embedded frontend tables
    std::vector<float> frontend_window;
    std::vector<float> frontend_mel_fb;

    std::vector<std::string> vocab;
};

class CohereV2Model final : public AudioModel {
public:
    explicit CohereV2Model(std::unique_ptr<Gguf> gguf);

    std::string architecture() const override { return "cohere_v2"; }
    std::string backend() const override { return "cpu"; }
    AudioRole role() const override { return AudioRole::Asr; }

    AudioTranscript transcribe(const float* pcm16k, size_t n_samples, const AudioRunOptions& opts) override;

    const CohereHparams& hparams() const { return hp_; }
    const CohereWeights& weights() const { return w_; }

private:
    std::unique_ptr<Gguf> gguf_;
    CohereHparams hp_;
    CohereWeights w_;
};

std::unique_ptr<AudioModel> load_cohere_v2_cpu(std::unique_ptr<Gguf> gguf);

}  // namespace tona::models::audio::cohere_v2
