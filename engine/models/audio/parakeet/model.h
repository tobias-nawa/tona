// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Parakeet Ultra (FastConformer + TDT + built-in VAD) GGUF model loader and AudioModel interface.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gguf/gguf.h"
#include "models/audio/ops/conv.h"
#include "models/audio/registry.h"

namespace tona::models::audio::parakeet {

struct ParakeetHparams {
    // Frontend
    int sample_rate = 16000;
    int n_fft = 512;
    int win_length = 400;
    int hop_length = 160;
    int n_mels = 128;
    float pre_emphasis = 0.97f;
    float f_min = 0.0f;
    float f_max = 8000.0f;

    // Encoder
    int n_layers = 24;
    int d_model = 1024;
    int n_heads = 8;
    int d_ff = 4096;
    int conv_kernel = 9;
    int subsampling_factor = 8;
    int subsampling_channels = 256;
    bool xscaling = false;

    // Predictor + Joint + TDT
    int pred_hidden = 640;
    int pred_layers = 2;
    int pred_vocab = 8193;
    int blank_id = 8192;
    int unk_id = 0;
    int joint_hidden = 640;
    int num_extra_outputs = 5;
    std::vector<int> durations = {0, 1, 2, 3, 4};
    int max_symbols = 10;
    bool global_symbol_budget = true;

    // Built-in VAD and long-form segmenter
    bool has_vad = false;
    int vad_hidden = 128;
    int vad_ctx_kernel = 5;
    float vad_threshold = 0.5f;
    float vad_min_speech_s = 0.1f;
    float vad_min_gap_s = 0.1f;
    float max_segment_s = 30.0f;
    float min_segment_s = 1.0f;
    float min_pause_s = 0.2f;
    float scan_block_s = 120.0f;
};

struct ParakeetBlockWeights {
    const float* norm_ff1_w = nullptr;
    const float* norm_ff1_b = nullptr;
    const TensorInfo* ff1_l1 = nullptr;
    const TensorInfo* ff1_l2 = nullptr;

    const float* norm_attn_w = nullptr;
    const float* norm_attn_b = nullptr;
    const TensorInfo* attn_q = nullptr;
    const TensorInfo* attn_k = nullptr;
    const TensorInfo* attn_v = nullptr;
    const TensorInfo* attn_out = nullptr;
    const TensorInfo* attn_pos = nullptr;
    const float* pos_bias_u = nullptr;
    const float* pos_bias_v = nullptr;

    const float* norm_conv_w = nullptr;
    const float* norm_conv_b = nullptr;
    const TensorInfo* conv_pw1 = nullptr;  // F16 [1, d_model, 2*d_model]
    const float* conv_dw_w = nullptr;      // F32 [conv_kernel, 1, d_model]
    std::vector<float> conv_dw_w_packed;   // Pre-packed [conv_kernel, d_model]
    const TensorInfo* conv_pw2 = nullptr;  // F16 [1, d_model, d_model]
    ops::FoldedBatchNorm1d conv_bn;

    const float* norm_ff2_w = nullptr;
    const float* norm_ff2_b = nullptr;
    const TensorInfo* ff2_l1 = nullptr;
    const TensorInfo* ff2_l2 = nullptr;

    const float* norm_out_w = nullptr;
    const float* norm_out_b = nullptr;
};

struct ParakeetLstmLayerWeights {
    const TensorInfo* wx = nullptr;  // Q8_0 [hidden, 4*hidden]
    const TensorInfo* wh = nullptr;  // Q8_0 [hidden, 4*hidden]
    const float* bias = nullptr;     // F32 [4*hidden]
};

struct ParakeetWeights {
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

    std::vector<ParakeetBlockWeights> blocks;

    // 2-layer LSTM predictor
    const TensorInfo* pred_embed = nullptr;
    std::vector<ParakeetLstmLayerWeights> lstm;

    // Joint network
    const TensorInfo* joint_enc_w = nullptr;
    const float* joint_enc_b = nullptr;
    const TensorInfo* joint_pred_w = nullptr;
    const float* joint_pred_b = nullptr;
    const TensorInfo* joint_out_w = nullptr;
    const float* joint_out_b = nullptr;

    // Built-in 3-layer F32 VAD head (optional)
    const float* vad_proj_w = nullptr;
    const float* vad_proj_b = nullptr;
    const float* vad_ctx_w = nullptr;
    std::vector<float> vad_ctx_w_packed;
    const float* vad_ctx_b = nullptr;
    const float* vad_out_w = nullptr;
    const float* vad_out_b = nullptr;

    std::vector<std::string> vocab;
};

class ParakeetModel final : public AudioModel {
public:
    explicit ParakeetModel(std::unique_ptr<Gguf> gguf);

    std::string architecture() const override { return "parakeet"; }
    std::string backend() const override { return "cpu"; }
    AudioRole role() const override { return AudioRole::Asr; }

    AudioTranscript transcribe(const float* pcm16k, size_t n_samples, const AudioRunOptions& opts) override;

    const ParakeetHparams& hparams() const { return hp_; }
    const ParakeetWeights& weights() const { return w_; }

private:
    std::unique_ptr<Gguf> gguf_;
    ParakeetHparams hp_;
    ParakeetWeights w_;
};

std::unique_ptr<AudioModel> load_parakeet_cpu(std::unique_ptr<Gguf> gguf);

}  // namespace tona::models::audio::parakeet
