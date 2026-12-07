// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU reference of Kolibri 1.1 (kolibri1), see ref.h for the interface. Structure follows Transformers
// modeling_kolibri1_1.py (5.24.1) and llama.cpp PR 32891: one residual stream, sandwich norms (attention output and
// FFN output are normalized before they join the residual), window attention with RoPE in 40 layers, indexed
// attention without positions in 10 (selection in cpu/ref_kolibri1_select.h, K/V rounded to NVFP4), 2 dense FFN layers
// and 48 MoE layers. Trace: `residual` has one entry per layer, `experts` one per MoE layer.
#pragma once

#include <cstdint>
#include <vector>

#include "models/kolibri1/kolibri1.h"
#include "models/ref/ref.h"

namespace tona::ref {

class Kolibri1Oracle final : public Oracle {
public:
    explicit Kolibri1Oracle(const Kolibri1Model& m);

    std::vector<float> step(int32_t token, Trace* trace = nullptr) override;
    int64_t pos() const override { return pos_; }
    void reset() override;
    int64_t max_ctx() const override { return m_.dims().native_context; }

private:
    std::vector<float> attention(uint32_t l, const std::vector<float>& x);
    std::vector<float> sparse_attention(uint32_t l, const std::vector<float>& q);
    std::vector<float> moe(uint32_t l, const std::vector<float>& x, std::vector<int>* chosen) const;

    const Kolibri1Model& m_;
    const Kolibri1Hparams& h_;
    int64_t pos_ = 0;

    // Raw K and V per layer that owns them: [position][KV heads x head_dim] (window layers: after RoPE)
    std::vector<std::vector<float>> kv_k_, kv_v_;
    // The pool of the latest pool layer for the current token
    std::vector<uint8_t> pool_;
};

}  // namespace tona::ref
