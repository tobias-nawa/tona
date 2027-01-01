// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/memory/memory_semantic.h"

#include <algorithm>
#include <cmath>

#include "context/text.h"

namespace tona::context {

namespace {

bool normalize_l2(std::vector<float>& vec) {
    if (vec.empty()) return false;
    double norm_sq = 0.0;
    for (const float v : vec) {
        if (!std::isfinite(v)) return false;
        norm_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    if (norm_sq <= 0.0) return false;
    const double inv = 1.0 / std::sqrt(norm_sq);
    for (float& v : vec) v = static_cast<float>(static_cast<double>(v) * inv);
    return true;
}

}  // namespace

SemanticMatcher::SemanticMatcher(EmbedFn embed, size_t cap) : embed_(std::move(embed)), cap_(cap) {}

std::vector<float> SemanticMatcher::embed(std::string_view text) const {
    if (!embed_ || text.empty()) return {};
    const Key key{hash64(text), text.size(), std::string(text)};
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (const auto it = index_.find(key); it != index_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            return it->second->vec;
        }
    }

    std::vector<float> vec;
    try {
        vec = embed_(text);
    } catch (...) {
        return {};
    }
    if (!normalize_l2(vec)) return {};

    if (cap_ > 0) {
        const std::lock_guard<std::mutex> lock(mu_);
        if (const auto it = index_.find(key); it != index_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            return it->second->vec;
        }
        while (index_.size() >= cap_ && !lru_.empty()) {
            index_.erase(lru_.back().key);
            lru_.pop_back();
        }
        lru_.push_front(CacheEntry{key, vec});
        index_.emplace(lru_.front().key, lru_.begin());
    }
    return vec;
}

double SemanticMatcher::cosine(std::string_view a, std::string_view b) const {
    if (!active() || a.empty() || b.empty()) return 0.0;
    const std::vector<float> va = embed(a);
    const std::vector<float> vb = embed(b);
    if (va.empty() || va.size() != vb.size()) return 0.0;
    double dot = 0.0;
    for (size_t i = 0; i < va.size(); i++) dot += static_cast<double>(va[i]) * static_cast<double>(vb[i]);
    return std::clamp(dot, -1.0, 1.0);
}

size_t SemanticMatcher::cached() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return index_.size();
}

}  // namespace tona::context
