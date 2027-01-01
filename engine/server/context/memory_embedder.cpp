// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/context/memory_embedder.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <vector>

#include "base/env.h"
#include "models/qwen3_embed/service.h"

namespace tona::server {

namespace {

namespace fs = std::filesystem;

std::string lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool is_gguf_file(const fs::directory_entry& entry) {
    std::error_code ec;
    if (!entry.is_regular_file(ec)) return false;
    return lower_ascii(entry.path().extension().string()) == ".gguf";
}

fs::path first_gguf_in(const fs::path& dir, bool filter_name) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return {};
    std::vector<fs::path> found;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!is_gguf_file(entry)) continue;
        if (filter_name) {
            const std::string low = lower_ascii(entry.path().filename().string());
            if (!low.contains("qwen3") || !low.contains("embed")) continue;
        }
        found.push_back(entry.path());
    }
    if (found.empty()) return {};
    std::sort(found.begin(), found.end());
    return found.front();
}

fs::path find_embed_gguf(const fs::path& models_dir) {
    if (fs::path nested = first_gguf_in(models_dir / "qwen3-embedding-0.6b", false); !nested.empty()) return nested;
    return first_gguf_in(models_dir, true);
}

struct LazyEmbedder {
    std::string path;
    std::mutex mu;
    bool attempted = false;
    std::unique_ptr<tona::qwen3_embed::EmbeddingService> service;

    std::vector<float> embed(std::string_view text) {
        if (text.empty()) return {};
        const std::lock_guard<std::mutex> lock(mu);
        if (!attempted) {
            attempted = true;
            try {
                service = std::make_unique<tona::qwen3_embed::EmbeddingService>(path, "cpu");
            } catch (const std::exception& e) {
                std::fprintf(stderr, "project memory embedder unavailable (%s): %s\n", path.c_str(), e.what());
            }
        }
        if (!service) return {};
        try {
            auto r = service->embed({std::string(text)});
            return r.vectors.empty() ? std::vector<float>{} : std::move(r.vectors[0]);
        } catch (const std::exception&) {
            return {};
        }
    }
};

}  // namespace

std::shared_ptr<context::SemanticMatcher> make_memory_semantic_matcher(const std::string& models_dir) {
    if (tona::env::integer("TONA_MEMORY_EMBED", 1) == 0 || models_dir.empty()) return nullptr;
    const fs::path gguf = find_embed_gguf(fs::path(models_dir));
    if (gguf.empty()) return nullptr;
    auto state = std::make_shared<LazyEmbedder>();
    state->path = gguf.string();
    return std::make_shared<context::SemanticMatcher>([state](std::string_view text) { return state->embed(text); });
}

}  // namespace tona::server
