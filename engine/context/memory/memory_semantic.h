// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Optional semantic similarity matcher for project memory: wraps an injected text embedding callback behind a bounded
// thread-safe LRU cache with L2 normalization. Keeps context/ free of model dependencies.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tona::context {

using EmbedFn = std::function<std::vector<float>(std::string_view)>;

class SemanticMatcher {
public:
    explicit SemanticMatcher(EmbedFn embed, size_t cap = 2048);
    SemanticMatcher(const SemanticMatcher&) = delete;
    SemanticMatcher& operator=(const SemanticMatcher&) = delete;

    bool active() const { return static_cast<bool>(embed_); }

    // L2-normalized embedding (cached in bounded LRU by hash64(text) + length + exact text); empty on error or empty
    // input.
    std::vector<float> embed(std::string_view text) const;

    // Cosine similarity in [-1, 1], or 0.0 when inactive, empty, or dimension mismatch.
    double cosine(std::string_view a, std::string_view b) const;

    size_t cached() const;

private:
    struct Key {
        uint64_t hash = 0;
        size_t len = 0;
        std::string text;
        bool operator==(const Key& o) const { return hash == o.hash && len == o.len && text == o.text; }
    };

    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            // Fibonacci hashing constant (2^64 / phi) to mix length into FNV-1a hash
            return static_cast<size_t>(k.hash ^ (k.len * 0x9e3779b97f4a7c15ULL));
        }
    };

    struct CacheEntry {
        Key key;
        std::vector<float> vec;
    };

    using Order = std::list<CacheEntry>;

    EmbedFn embed_;
    size_t cap_ = 2048;
    mutable std::mutex mu_;
    mutable Order lru_;
    mutable std::unordered_map<Key, Order::iterator, KeyHash> index_;
};

}  // namespace tona::context
