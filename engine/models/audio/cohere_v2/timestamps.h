// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Layer-8 CTC Viterbi forced alignment and Layer-24 10 ms boundary head + DP refiner for Cohere Transcribe 2.0.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "models/audio/cohere_v2/encoder_cpu.h"
#include "models/audio/cohere_v2/model.h"
#include "models/audio/dsp/mel.h"
#include "models/audio/registry.h"

namespace tona::models::audio::cohere_v2 {

struct TimestampInput {
    const std::vector<int32_t>* token_ids = nullptr;
    const EncoderOutput* enc = nullptr;
    const dsp::MelSpectrogram* mel = nullptr;
    const std::string* language = nullptr;
    int64_t offset_ms = 0;
    int n_threads = 1;
};

// Aligns decoded tokens to word-level millisecond timestamps using Layer-8 CTC Viterbi alignment
// and (when available) Layer-24 10 ms dilated boundary refinement.
std::vector<AudioWord> align_word_timestamps(const CohereHparams& hp, const CohereWeights& w,
                                             const TimestampInput& input);

}  // namespace tona::models::audio::cohere_v2
