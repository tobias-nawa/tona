// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/qwen3_embed/service.h"

#include <format>
#include <stdexcept>
#include <utility>

namespace tona::qwen3_embed {

EmbeddingService::EmbeddingService(const std::string& path, const std::string& backend)
    : model_(std::make_unique<Model>(path)) {
    if (backend == "cpu-f32") {
        embedder_ = make_cpu_embedder(*model_, true);
        return;
    }
    if (backend == "cpu" || backend == "auto") {
        embedder_ = make_cpu_embedder(*model_);
        return;
    }
    throw std::runtime_error(
        std::format("embedding backend {}: pass a registry-created embedder or use cpu / cpu-f32", backend));
}

EmbeddingService::EmbeddingService(std::unique_ptr<Model> model, std::unique_ptr<Embedder> embedder)
    : model_(std::move(model)), embedder_(std::move(embedder)) {
    if (!model_ || !embedder_) throw std::invalid_argument("EmbeddingService requires non-null model and embedder");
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
