// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/qwen3_embed/service.h"

#include <format>
#include <stdexcept>

namespace tona::qwen3_embed {

EmbeddingService::EmbeddingService(const std::string& path, const std::string& backend)
    : model_(std::make_unique<Model>(path)) {
    if (backend == "cpu-f32") {
        embedder_ = make_cpu_embedder(*model_, true);
        return;
    }
    if (backend == "cpu") {
        embedder_ = make_cpu_embedder(*model_);
        return;
    }
    if (backend == "cuda") {
        if (!has_backend("cuda"))
            throw std::runtime_error("this build has no CUDA path (cmake -DTONA_BACKEND_CUDA=ON)");
        embedder_ = create_backend("cuda", *model_, 0);
        return;
    }
    if (backend == "auto") {
        if (has_backend("cuda") && probe_backend("cuda")) {
            embedder_ = create_backend("cuda", *model_, 0);
            return;
        }
        embedder_ = make_cpu_embedder(*model_);
        return;
    }
    throw std::runtime_error(
        std::format("embedding backend {}: only cpu, cuda and auto exist for this model", backend));
}

Embedded EmbeddingService::embed(const std::vector<std::string>& texts) {
    std::vector<std::vector<int32_t>> seqs;
    Embedded r;
    for (const std::string& t : texts) {
        seqs.push_back(model_->encode(t));
        r.tokens += (int64_t)seqs.back().size();
    }
    const std::lock_guard lk(mu_);
    r.vectors = embedder_->embed(seqs);
    r.seconds = embedder_->last_seconds();
    return r;
}

}  // namespace tona::qwen3_embed
