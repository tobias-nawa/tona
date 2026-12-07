// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/qwen3_embed/embedder.h"

#include <cmath>
#include <format>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace tona::qwen3_embed {

namespace {

struct Entry {
    BackendFactory factory;
    BackendProbe probe;
};

struct Registry {
    std::mutex mu;
    std::unordered_map<std::string, Entry> entries;
};

Registry& registry() {
    static Registry r;
    return r;
}

}  // namespace

void register_backend(const std::string& name, BackendFactory factory, BackendProbe probe) {
    Registry& r = registry();
    const std::lock_guard lk(r.mu);
    if (!factory) {
        r.entries.erase(name);
        return;
    }
    r.entries[name] = {std::move(factory), std::move(probe)};
}

bool has_backend(const std::string& name) {
    Registry& r = registry();
    const std::lock_guard lk(r.mu);
    return r.entries.contains(name);
}

bool probe_backend(const std::string& name) {
    BackendProbe probe;
    {
        Registry& r = registry();
        const std::lock_guard lk(r.mu);
        const auto it = r.entries.find(name);
        if (it == r.entries.end()) return false;
        probe = it->second.probe;
    }
    return !probe || probe();
}

std::unique_ptr<Embedder> create_backend(const std::string& name, const Model& m, int device) {
    BackendFactory factory;
    {
        Registry& r = registry();
        const std::lock_guard lk(r.mu);
        const auto it = r.entries.find(name);
        if (it != r.entries.end()) factory = it->second.factory;
    }
    if (!factory) throw std::runtime_error(std::format("embedding backend {} is not registered in this build", name));
    return factory(m, device);
}

void check_sequence(const Dims& d, const std::vector<int32_t>& seq) {
    if (seq.empty() || seq.size() > (size_t)kMaxSeqTokens)
        throw std::invalid_argument(std::format("input has {} tokens, allowed are 1 to {}", seq.size(), kMaxSeqTokens));
    for (int32_t t : seq)
        if (t < 0 || (uint32_t)t >= d.vocab) throw std::invalid_argument("token id outside the vocabulary");
}

RopeTable make_rope_table(int head_dim, float base, int n_pos) {
    RopeTable t;
    t.half = head_dim / 2;
    t.cos.resize((size_t)n_pos * t.half);
    t.sin.resize(t.cos.size());
    for (int p = 0; p < n_pos; p++) {
        for (int i = 0; i < t.half; i++) {
            const double theta = (double)p * std::pow((double)base, -2.0 * i / head_dim);
            t.cos[(size_t)p * t.half + i] = (float)std::cos(theta);
            t.sin[(size_t)p * t.half + i] = (float)std::sin(theta);
        }
    }
    return t;
}

}  // namespace tona::qwen3_embed
