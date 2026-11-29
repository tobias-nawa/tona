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
    if (backend != "cpu" && backend != "cuda" && backend != "auto")
        throw std::runtime_error(
            std::format("embedding backend {}: only cpu, cuda and auto exist for this model", backend));
#ifdef TONA_EMBED_CUDA
    if (backend != "cpu") {
        embedder_ = make_cuda_embedder(*model_, 0);
        return;
    }
#else
    if (backend == "cuda") throw std::runtime_error("this build has no CUDA path (cmake -DTONA_EMBED_CUDA=ON)");
#endif
    embedder_ = make_cpu_embedder(*model_);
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
