// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the server asks of an embedding model: token ids in, unit vectors out. One implementation per backend
// (cpu.cpp: the reference; backends/<name>/models/qwen3_embed/: GPU paths); all compute the same arithmetic (q8.h).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "models/qwen3_embed/model.h"

namespace tona::qwen3_embed {

// Longest input in tokens, EOS included: the cost of attention grows with its square and a longer text should be
// chunked by the caller anyway
constexpr int kMaxSeqTokens = 8192;

class Embedder {
public:
    virtual ~Embedder() = default;
    // One vector (L2-normalized, Dims::d floats) per sequence. Every sequence ends with the EOS token and has between 1
    // and kMaxSeqTokens tokens; the order of the vectors is the order of the sequences. Throws on a bad sequence.
    virtual std::vector<std::vector<float>> embed(const std::vector<std::vector<int32_t>>& seqs) = 0;
    virtual std::string backend() const = 0;
    // Seconds the last embed() call took on the device (for throughput figures)
    virtual double last_seconds() const { return 0; }
};

// exact_activations: the diagnostic of q8.h (F32 activations); never for serving
std::unique_ptr<Embedder> make_cpu_embedder(const Model& m, bool exact_activations = false);

// Backend-registered GPU embedder factory: backends register themselves in register_builtin() so models/qwen3_embed
// stays free of backend-specific #ifdefs and headers. Passing an empty factory unregisters the backend name.
using BackendFactory = std::function<std::unique_ptr<Embedder>(const Model&, int device)>;
using BackendProbe = std::function<bool()>;
void register_backend(const std::string& name, BackendFactory factory, BackendProbe probe = {});
bool has_backend(const std::string& name);
bool probe_backend(const std::string& name);
std::unique_ptr<Embedder> create_backend(const std::string& name, const Model& m, int device = 0);

// Rejects a sequence the embedders do not take (empty, too long, token outside the vocabulary)
void check_sequence(const Dims& d, const std::vector<int32_t>& seq);

// cos and sin of position * theta_i for the pairs (i, i + head_dim / 2) of NeoX RoPE, [pos][i], computed in double:
// both backends read this table, so they rotate identically
struct RopeTable {
    int half = 0;
    std::vector<float> cos, sin;
};
RopeTable make_rope_table(int head_dim, float base, int n_pos);

}  // namespace tona::qwen3_embed
