// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Nemotron-3-Diarization GGUF loader, hyperparameters, weights, and AudioModel interface.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gguf/gguf.h"
#include "models/audio/registry.h"

namespace tona::models::audio::nemotron_diar {

struct NemotronDiarHparams {
    // Frontend (16 kHz, 128-mel log spectrogram, no per-feature normalization)
    int sample_rate = 16000;
    int n_mels = 128;
    int n_fft = 512;
    int hop_length = 160;
    int win_length = 400;
    float pre_emphasis = 0.97f;
    bool hann_symmetric = true;

    // Encoder and subpixel upsampler head
    int max_speakers = 8;
    int frame_hop = 1280;
    int output_hop = 160;
    int upsample_factor = 8;
    int n_layers = 31;
    int d_model = 512;
    int n_heads = 8;
    int d_ff = 2048;
    int feat_in = 128;
    int subsampling_factor = 8;
    float rope_base = 10000.0f;
    float rotary_fraction = 1.0f;
    float layer_norm_eps = 1e-5f;
    int head_d_model = 192;

    // Arrival-Order Speaker Cache (AOSC) parameters (arXiv:2507.18446)
    int spkcache_sil_frames_per_spk = 1;
    float pred_score_threshold = 0.25f;
    float scores_boost_latest = 0.05f;
    float sil_threshold = 0.20f;
    float strong_boost_rate = 0.75f;
    float weak_boost_rate = 1.5f;
    float min_pos_scores_rate = 0.5f;
    int max_index = 99999;

    // Streaming window parameters (in 80 ms encoder frames)
    int spkcache_len = 264;
    int fifo_len = 40;
    int chunk_len = 340;
    int chunk_right_context = 40;
    int spkcache_update_period = 300;
};

struct NemotronDiarBlockWeights {
    const float* norm1_w = nullptr;
    const float* norm1_b = nullptr;
    const TensorInfo* attn_qkv = nullptr;    // Q8_0 [d_model, 3 * d_model]
    const TensorInfo* attn_out_w = nullptr;  // Q8_0 [d_model, d_model]
    const float* attn_out_b = nullptr;       // F32 [d_model]

    const float* norm2_w = nullptr;
    const float* norm2_b = nullptr;
    const TensorInfo* ff_in_w = nullptr;   // Q8_0 [d_model, d_ff]
    const float* ff_in_b = nullptr;        // F32 [d_ff]
    const TensorInfo* ff_out_w = nullptr;  // Q8_0 [d_ff, d_model]
    const float* ff_out_b = nullptr;       // F32 [d_model]
};

struct NemotronDiarWeights {
    // Embedded frontend tables (copied for MelConfig)
    std::vector<float> frontend_window;
    std::vector<float> frontend_mel_fb;

    // Pre-encode feature stacking projection and embedding norm
    const TensorInfo* pre_encode_proj = nullptr;  // Q8_0 [subsampling_factor * feat_in, d_model]
    const float* embed_norm_w = nullptr;          // F32 [d_model]
    const float* embed_norm_b = nullptr;          // F32 [d_model]

    // 31-layer Pre-LN RoPE Transformer encoder
    std::vector<NemotronDiarBlockWeights> blocks;
    const float* final_norm_w = nullptr;  // F32 [d_model]
    const float* final_norm_b = nullptr;  // F32 [d_model]

    // Diarization head: encoder_proj -> subpixel Conv1d -> fc1 -> single_spk_head
    const TensorInfo* encoder_proj_w = nullptr;  // Q8_0 [d_model, head_d_model]
    const float* encoder_proj_b = nullptr;       // F32 [head_d_model]
    // Repacked Conv1d weight [c_out, k * c_in] for im2col + gemm_f32
    std::vector<float> upsample_conv_w_okc;
    const float* upsample_conv_b = nullptr;  // F32 [upsample_factor * head_d_model]
    int upsample_kernel = 3;
    const TensorInfo* fc1_w = nullptr;              // Q8_0 [head_d_model, head_d_model]
    const float* fc1_b = nullptr;                   // F32 [head_d_model]
    const TensorInfo* single_spk_head_w = nullptr;  // Q8_0 [head_d_model, max_speakers]
    const float* single_spk_head_b = nullptr;       // F32 [max_speakers]

    // Learnable silence embedding for AOSC separator and padding slots
    const float* sil_emb = nullptr;  // F32 [d_model]
};

class NemotronDiarModel final : public AudioModel {
public:
    explicit NemotronDiarModel(std::unique_ptr<Gguf> gguf);

    std::string architecture() const override { return "nemotron3_diar"; }
    std::string backend() const override { return "cpu"; }
    AudioRole role() const override { return AudioRole::Diarization; }

    std::vector<AudioSpeakerSpan> diarize(const float* pcm16k, size_t n_samples, const AudioRunOptions& opts) override;

    // Runs full streaming diarization and returns raw 10 ms probabilities [n_frames_10ms * max_speakers].
    std::vector<float> predict_frame_probs(const float* pcm16k, size_t n_samples, int n_threads,
                                           int& out_frames_10ms) const;

    const NemotronDiarHparams& hparams() const { return hp_; }
    const NemotronDiarWeights& weights() const { return w_; }

private:
    std::unique_ptr<Gguf> gguf_;
    NemotronDiarHparams hp_;
    NemotronDiarWeights w_;
};

std::unique_ptr<AudioModel> load_nemotron_diar_cpu(std::unique_ptr<Gguf> gguf);

}  // namespace tona::models::audio::nemotron_diar
