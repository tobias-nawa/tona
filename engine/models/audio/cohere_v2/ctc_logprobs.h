// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Log probabilities of the CTC head of Cohere Transcribe 2.0 for the forced alignment of the decoded tokens.
#pragma once

#include <cstdint>
#include <vector>

#include "models/audio/cohere_v2/model.h"

namespace tona::models::audio::cohere_v2 {

struct CtcLogProbs {
    std::vector<float> blank;  // [t_enc]
    std::vector<float> label;  // [t_enc, n_labels]
};

// Projects the layer-8 hidden states to the CTC classes and returns the log probability of the blank class and of
// each label at every frame.
CtcLogProbs compute_ctc_log_probs(const CohereHparams& hp, const CohereWeights& w, const float* ctc_hidden, int t_enc,
                                  const std::vector<int32_t>& labels, int n_threads);

}  // namespace tona::models::audio::cohere_v2
