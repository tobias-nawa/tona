// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// FP32 reference of the Qwen2 language model with multimodal rotary positions (M-RoPE) and a KV cache.
#pragma once

#include <cstdint>
#include <vector>

#include "models/mineru/hparams.h"
#include "models/mineru/oracle_ops.h"
#include "models/mineru/prompt.h"

namespace tona::mineru::ref {

class LmOracle {
public:
    LmOracle(const TextHparams& hp, const TextWeights& w, int threads, const Kernels& kernels = {});

    void reset() { len_ = 0; }
    int length() const { return len_; }

    // Token embedding row in FP32
    void embed(int32_t token, float* out) const;

    // Appends n positions (embeddings [n, n_embd], rope positions pos[n]) to the cache and returns the logits of the
    // last one. Throws std::runtime_error when the context is full.
    const std::vector<float>& forward(const float* emb, int n, const Pos3* pos);

private:
    void layer(int il, int n, const Pos3* pos);
    void attend(int il, int n);

    TextHparams hp_;
    TextWeights w_;
    int threads_;
    Kernels kern_;
    int len_ = 0;
    std::vector<std::vector<float>> k_, v_;  // [layer][position, kv head, head_dim]
    std::vector<float> x_, norm_, q_, kk_, vv_, att_, proj_, gate_, up_, logits_;
    std::vector<float> inv_freq_;
};

}  // namespace tona::mineru::ref
