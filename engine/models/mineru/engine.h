// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the generation loop needs from a compute path: the FP32 oracle (oracle_engine.cpp) and the fast path
// (fast_engine.cpp) both implement it, so the loop, the sampler and the prompt are shared and the two paths differ in
// arithmetic only.
#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

#include "models/mineru/image_prep.h"
#include "models/mineru/prompt.h"

namespace tona::mineru {

class Engine {
public:
    virtual ~Engine() = default;
    // Image features [n_tokens, n_embd]; empty when `cancel` stopped it
    virtual std::vector<float> encode_image(const PreparedImage& img, const std::atomic<bool>* cancel) = 0;
    virtual void reset() = 0;
    virtual void embed(int32_t token, float* out) const = 0;
    // Appends n positions to the sequence and returns the logits of the last one
    virtual const std::vector<float>& forward(const float* emb, int n, const Pos3* pos) = 0;
    virtual int context_length() const = 0;
};

}  // namespace tona::mineru
