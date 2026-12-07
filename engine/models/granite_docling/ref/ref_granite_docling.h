// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU FP32 reference oracle for Granite Docling V2 (500M and 2B): dense GQA + 1D NeoX RoPE + RMSNorm + SwiGLU +
// Granite muP scaling (embedding, attention, residual, logits) + DeepStack visual residual injection.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "models/granite_docling/granite_docling.h"
#include "models/granite_docling/vision.h"
#include "models/ref/ref.h"

namespace tona::ref {

class GraniteDoclingOracle final : public Oracle {
public:
    explicit GraniteDoclingOracle(const GraniteDoclingModel& m);
    void reset() override;
    std::vector<float> step(int32_t token, Trace* trace = nullptr) override;
    int64_t pos() const override { return pos_; }
    int64_t max_ctx() const override { return h_.native_context; }
    std::unique_ptr<Snapshot> snapshot() const override;
    void restore(const Snapshot& snap) override;

    // Step one token from a pre-embedding_multiplier vector [d] with optional DeepStack vectors [0..K-1] injected
    // after early decoder layers 0..K-1.
    std::vector<float> step_embed(const float* raw_embed, const std::vector<const float*>& deepstack,
                                  Trace* trace = nullptr);

    // Layer-by-layer causal prefill of a prompt sequence (substituting image_token_id positions with vision features
    // and injecting DeepStack taps into early decoder layers), returning the final token's logits [vocab].
    std::vector<float> prefill_batch(const std::vector<int32_t>& tokens,
                                     const GraniteDoclingVisionOutput* vision = nullptr, Trace* trace = nullptr);

private:
    void apply_rope_neox(float* v, uint32_t n_heads, int64_t pos) const;
    std::vector<float> attend_scaled(uint32_t l, const float* q, int64_t max_pos) const;
    std::vector<float> attention(uint32_t l, const std::vector<float>& x, int64_t pos);
    std::vector<float> ffn(uint32_t l, const std::vector<float>& x) const;
    std::vector<float> final_logits(const std::vector<float>& x) const;

    const GraniteDoclingModel& m_;
    const GraniteDoclingHparams& h_;
    std::vector<double> inv_freq_;
    int64_t pos_ = 0;
    std::vector<std::vector<float>> kc_, vc_;  // [n_layer][pos * n_head_kv * head_dim]
};

}  // namespace tona::ref
