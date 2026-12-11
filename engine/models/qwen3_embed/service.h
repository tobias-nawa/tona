// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Text in, vectors out: the model file, its tokenizer and the embedder of a backend behind one lock. What the server
// route and the tools use.
#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "models/qwen3_embed/embedder.h"

namespace tona::qwen3_embed {

struct Embedded {
    std::vector<std::vector<float>> vectors;
    int64_t tokens = 0;  // all tokens of the call, EOS included
    double seconds = 0;  // time of the embedder (device time, not tokenizing)
};

class EmbeddingService {
public:
    // Standalone CPU constructor for unit tests ("cpu", "cpu-f32", or "auto" -> CPU). Programs with GPU backends
    // construct the Embedder through core/registry.h (create_embed) and pass it to the two-argument constructor.
    EmbeddingService(const std::string& path, const std::string& backend);
    EmbeddingService(std::unique_ptr<Model> model, std::unique_ptr<Embedder> embedder);

    // One vector per text; the texts are tokenized as plain text. Throws std::invalid_argument for an input the model
    // does not take (empty, over kMaxSeqTokens tokens). One call at a time.
    Embedded embed(const std::vector<std::string>& texts);

    const Model& model() const { return *model_; }
    std::string backend() const { return embedder_->backend(); }

private:
    std::unique_ptr<Model> model_;
    std::unique_ptr<Embedder> embedder_;
    std::mutex mu_;
};

}  // namespace tona::qwen3_embed
