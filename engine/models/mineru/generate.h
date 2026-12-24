// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#pragma once

#include "gguf/tokenizer.h"
#include "models/mineru/engine.h"
#include "models/mineru/hparams.h"
#include "models/mineru/mineru_model.h"

namespace tona::mineru {

struct GenerateContext {
    Engine& engine;
    const Tokenizer& tokenizer;
    const SpecialTokens& special;
    const VisionHparams& vision;
    int n_embd;
};

// The whole request: preprocessing, vision encoder, prefill, then token by token until a stop token, max_tokens or
// cancel. Throws std::runtime_error for an image that cannot be read or a prompt that does not fit the context.
GenerateResult run_generate(const GenerateContext& ctx, const GenerateRequest& req);

// The requests as independent sequences of one batched run (Engine::max_seqs() > 1): the images go through the tower
// together, the prompts through one pass, and every step advances all sequences that have not finished. Each result
// equals what run_generate gives for its request alone, up to the arithmetic of the engine. With an engine of one
// sequence, or one request, the requests are read one after the other with run_generate.
std::vector<GenerateResult> run_generate_many(const GenerateContext& ctx, const std::vector<GenerateRequest>& reqs);

// Pieces of the loop that run_generate_many shares
bool cancelled(const GenerateRequest& req);
bool is_stop(const SpecialTokens& sp, int32_t t);
std::vector<float> prompt_embeddings(const GenerateContext& ctx, const Prompt& p, const std::vector<float>& image);

}  // namespace tona::mineru
