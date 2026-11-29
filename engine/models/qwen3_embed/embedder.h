// What the server asks of an embedding model: token ids in, unit vectors out. One implementation per backend
// (cpu.cpp: the reference, cuda/: the GPU path); both compute the same arithmetic (q8.h).
#pragma once

#include <cstdint>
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
    // Tokens the last embed() call computed, and the seconds it took on the device (for throughput figures)
    virtual double last_seconds() const { return 0; }
};

// exact_activations: the diagnostic of q8.h (F32 activations); never for serving
std::unique_ptr<Embedder> make_cpu_embedder(const Model& m, bool exact_activations = false);
#ifdef TONA_EMBED_CUDA
std::unique_ptr<Embedder> make_cuda_embedder(const Model& m, int device);
#endif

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
