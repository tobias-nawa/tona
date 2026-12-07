// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU f32 reference oracle for mistral3 (Ministral 3 14B Instruct 2512).
#pragma once

#include <cstdint>
#include <vector>

#include "models/ministral3/ministral3.h"
#include "models/ref/ref.h"

namespace tona::ref {

class Mistral3Oracle final : public Oracle {
public:
    explicit Mistral3Oracle(const Mistral3Model& m);
    void reset() override;
    std::vector<float> step(int32_t token, Trace* trace = nullptr) override;
    int64_t pos() const override { return pos_; }
    int64_t max_ctx() const override { return h_.native_context; }

private:
    void apply_rope_norm(float* v, uint32_t n_heads, int64_t pos, float q_scale) const;
    std::vector<float> attention(uint32_t l, const std::vector<float>& x);
    std::vector<float> ffn(uint32_t l, const std::vector<float>& x) const;

    const Mistral3Model& m_;
    const Mistral3Hparams& h_;
    std::vector<double> inv_freq_;
    int64_t pos_ = 0;
    std::vector<std::vector<float>> kc_, vc_;  // [n_layer][pos * n_kv * hd]
};

}  // namespace tona::ref
