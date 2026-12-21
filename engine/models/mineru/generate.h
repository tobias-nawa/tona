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

}  // namespace tona::mineru
