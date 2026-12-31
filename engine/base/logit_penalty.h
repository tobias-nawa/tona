// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The arithmetic of the logit penalties, shared by the server sampler and the MinerU sampler so that both apply the
// same formula: repetition penalty of CTRL (Keskar et al., arXiv 1909.05858) as in transformers'
// RepetitionPenaltyLogitsProcessor, presence and frequency penalty as in the OpenAI API.
#pragma once

namespace tona::logit {

// Positive logits are divided, negative ones multiplied, so the token always becomes less likely (p > 0)
inline float repetition_penalized(float logit, float p) { return logit > 0.0f ? logit / p : logit * p; }

// presence: once for a token that occurred; frequency: once per occurrence
inline float count_penalized(float logit, int count, float presence, float frequency) {
    logit -= static_cast<float>(count) * frequency + presence;
    return logit;
}

}  // namespace tona::logit
