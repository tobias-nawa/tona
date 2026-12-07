// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Qwen3-Embedding (dense Qwen3 decoder, last-token pooling): hyperparameters and shape-checked tensors of one GGUF.
// A model of its own, not an ArchId of the chat engine: it has no experts, no decode and no KV cache across requests.
// Weights are Q8_0 (the GGUF the model card ships); another type stops the load.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf/gguf.h"
#include "gguf/tokenizer.h"
#include "models/binder.h"
#include "models/blocks.h"

namespace tona::qwen3_embed {

constexpr uint32_t kGgmlF32 = 0, kGgmlQ8_0 = 8;
constexpr uint32_t kPoolingLast = 3;  // qwen3.pooling_type in the GGUF (llama.cpp LLAMA_POOLING_TYPE_LAST)

struct Dims {
    uint32_t vocab = 0, d = 0, n_layer = 0, n_head = 0, n_head_kv = 0, head_dim = 0, ff = 0, context = 0;
    float rope_base = 0, eps = 0;
    int32_t eos = -1;  // appended to every input (tokenizer.ggml.add_eos_token); the pooled vector is its hidden state
    uint32_t q_dim() const { return n_head * head_dim; }
    uint32_t kv_dim() const { return n_head_kv * head_dim; }
};

struct Layer {
    T attn_norm = nullptr, ffn_norm = nullptr;
    GatedAttentionWeights attn;
    T gate = nullptr, up = nullptr, down = nullptr;
};

// True if the file is an embedding model of this module: architecture qwen3 with last-token pooling
bool is_qwen3_embedding(const Gguf& g);

class Model {
public:
    // Throws with the reason if the file is not a Qwen3 embedding GGUF this module computes
    explicit Model(const std::string& path);

    const Gguf& gguf() const { return gguf_; }
    const Dims& dims() const { return dims_; }
    const std::vector<Layer>& layers() const { return layers_; }
    T tok_embd() const { return tok_embd_; }
    T out_norm() const { return out_norm_; }
    const Tokenizer& tokenizer() const { return tok_; }

    // Token ids of a text followed by the EOS token; the text is plain (special tokens in it stay text)
    std::vector<int32_t> encode(const std::string& text) const;
    std::string name() const;

private:
    Gguf gguf_;
    Dims dims_;
    std::vector<Layer> layers_;
    T tok_embd_ = nullptr, out_norm_ = nullptr;
    Tokenizer tok_;
};

}  // namespace tona::qwen3_embed
