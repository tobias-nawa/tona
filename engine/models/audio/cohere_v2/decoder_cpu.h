// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Autoregressive GQA + Cross-Attention KV-cached Transformer decoder for Cohere Transcribe 2.0.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "models/audio/cohere_v2/model.h"

namespace tona::models::audio::cohere_v2 {

struct DecodeResult {
    std::vector<int32_t> token_ids;  // generated token IDs (excluding prefix and EOS)
    std::string detected_language;
};

// Resolves a requested ISO language tag (or empty for auto) to its Cohere prompt language token ID.
int32_t resolve_language_token(const CohereHparams& hp, const std::string& language, std::string& resolved_lang_out);

// Runs greedy autoregressive decoding with cached encoder cross-attention K/V and incremental self-attention KV cache.
DecodeResult run_decoder_cpu(const CohereHparams& hp, const CohereWeights& w, const float* enc_proj, int t_enc,
                             const std::string& language, int n_threads);

// Decodes generated token IDs into a trimmed transcript string, respecting no-space languages (ja, zh).
std::string detokenize_cohere_tokens(const CohereHparams& hp, const CohereWeights& w,
                                     const std::vector<int32_t>& token_ids, const std::string& language);

}  // namespace tona::models::audio::cohere_v2
