// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU f32 reference oracle for mistral3 (Ministral 3 14B Instruct 2512).
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "models/kv_int8.h"
#include "models/ministral3/ministral3.h"
#include "models/ref/ref.h"

namespace tona::ref {

class Mistral3Oracle final : public Oracle {
public:
    // row: K and V go through the bytes of that quantized KV row (kv_int8.h) before the attention reads them, as in the
    // GPU backends. Default: TONA_REF_KV8 = 1 or int8, k8v4 (int4 is not a Ministral format: 4-bit keys lose on prose)
    explicit Mistral3Oracle(const Mistral3Model& m);
    Mistral3Oracle(const Mistral3Model& m, std::optional<kv8::RowFormat> row);
    void reset() override;
    std::vector<float> step(int32_t token, Trace* trace = nullptr) override;
    std::vector<float> step_image_row(const float* row, int width, Trace* trace = nullptr) override;
    bool supports_image_rows() const override { return true; }
    int64_t pos() const override { return pos_; }
    int64_t max_ctx() const override { return h_.native_context; }

private:
    void apply_rope_norm(float* v, uint32_t n_heads, int64_t pos, float q_scale) const;
    std::vector<float> attention(uint32_t l, const std::vector<float>& x);
    std::vector<float> ffn(uint32_t l, const std::vector<float>& x) const;
    std::vector<float> step_from(std::vector<float> x, Trace* trace);

    const Mistral3Model& m_;
    const Mistral3Hparams& h_;
    std::vector<double> inv_freq_;
    int64_t pos_ = 0;
    std::optional<kv8::RowFormat> kv_row_;
    std::vector<std::vector<float>> kc_, vc_;  // [n_layer][pos * n_kv * hd]
};

}  // namespace tona::ref
