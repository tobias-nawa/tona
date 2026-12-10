// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// 2-layer LSTM predictor, Joint network, and greedy TDT transducer decoder for Parakeet Ultra.
#pragma once

#include <vector>

#include "models/audio/dsp/sp_decode.h"
#include "models/audio/parakeet/model.h"

namespace tona::models::audio::parakeet {

// Runs greedy Token-and-Duration Transducer (TDT) decoding on encoder outputs [t_enc, d_model].
std::vector<dsp::TimedToken> run_tdt_decode(const ParakeetHparams& hp, const ParakeetWeights& w, const float* enc_out,
                                            int t_enc, int n_threads);

}  // namespace tona::models::audio::parakeet
