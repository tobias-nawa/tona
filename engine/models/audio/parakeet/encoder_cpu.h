// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU FastConformer encoder and 8x depthwise-separable Conv2D subsampler for Parakeet Ultra.
#pragma once

#include <vector>

#include "models/audio/dsp/mel.h"
#include "models/audio/parakeet/model.h"

namespace tona::models::audio::parakeet {

// Runs the 8x Conv2D subsampler + linear projection, outputting [t_enc_out, d_model].
std::vector<float> run_subsampler_cpu(const ParakeetHparams& hp, const ParakeetWeights& w,
                                      const dsp::MelSpectrogram& mel, int& t_enc_out, int n_threads);

// Runs the full FastConformer encoder (subsampler + N Conformer blocks), outputting [t_enc_out, d_model].
std::vector<float> run_encoder_cpu(const ParakeetHparams& hp, const ParakeetWeights& w, const dsp::MelSpectrogram& mel,
                                   int& t_enc_out, int n_threads);

}  // namespace tona::models::audio::parakeet
