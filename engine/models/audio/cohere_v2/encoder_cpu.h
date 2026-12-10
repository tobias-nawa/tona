// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU execution for Cohere Transcribe 2.0 8x Conv2D subsampler and 48-layer RoPE/QK-Norm Conformer encoder.
#pragma once

#include <vector>

#include "models/audio/cohere_v2/model.h"
#include "models/audio/dsp/mel.h"

namespace tona::models::audio::cohere_v2 {

struct EncoderOutput {
    int t_enc = 0;
    std::vector<float> enc_proj;         // [t_enc, dec_d_model] after enc.final_norm + enc_dec_proj
    std::vector<float> ctc_hidden;       // [t_enc, enc_d_model] tapped from ts_ctc_layer (optional)
    std::vector<float> boundary_hidden;  // [t_enc, enc_d_model] tapped from ts_boundary_layer (optional)
};

// Runs the 8x depthwise-separable Conv2D subsampler with SiLU activations -> [t_enc, enc_d_model].
std::vector<float> run_subsampler_cpu(const CohereHparams& hp, const CohereWeights& w, const dsp::MelSpectrogram& mel,
                                      int& t_enc_out, int n_threads);

// Runs the full Conformer encoder, capturing optional CTC and boundary layer taps plus enc_dec_proj output.
EncoderOutput run_encoder_cpu(const CohereHparams& hp, const CohereWeights& w, const dsp::MelSpectrogram& mel,
                              bool capture_timestamps, int n_threads);

}  // namespace tona::models::audio::cohere_v2
