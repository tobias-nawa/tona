// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Model description for Granite Docling V2 (500M and 2B): dense GQA text decoder with SwiGLU FFN, RMSNorm, 1D NeoX
// RoPE, Granite muP scaling multipliers, DeepStack visual residual injection, and optional embedded SigLIP2 vision
// encoder + pixel-shuffle connector.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "models/binder.h"
#include "models/granite_docling/hparams.h"
#include "models/granite_docling/vision.h"
#include "models/model_base.h"

namespace tona {

struct GraniteDoclingLayer {
    T attn_norm = nullptr;
    T attn_q = nullptr, attn_k = nullptr, attn_v = nullptr, attn_output = nullptr;
    T ffn_norm = nullptr;
    T ffn_gate = nullptr, ffn_up = nullptr, ffn_down = nullptr;
};

class GraniteDoclingModel final : public ModelBase {
public:
    static constexpr ArchId ARCH = ArchId::GraniteDocling;

    explicit GraniteDoclingModel(const std::string& path) : GraniteDoclingModel(Gguf(path)) {}
    explicit GraniteDoclingModel(Gguf&& gguf);

    const GraniteDoclingHparams& hp() const { return hp_; }
    const std::vector<GraniteDoclingLayer>& layers() const { return layers_; }
    T tok_embd() const { return tok_embd_; }
    T output_norm() const { return output_norm_; }
    T output() const { return output_; }
    bool has_vision_weights() const { return has_vision_weights_; }
    const GraniteDoclingVisionWeights& vision_weights() const { return vision_; }

    WeightPlan plan() const override;
    MoeShape moe_shape() const override;
    const MoeWeights& moe_weights(uint32_t) const override;
    uint32_t n_blocks() const override { return hp_.n_layer; }
    int moe_ordinal(uint32_t) const override { return -1; }
    bool has_kv(uint32_t) const override { return true; }
    T embedding_table() const override { return tok_embd_; }
    T lm_head() const override { return output_; }
    ChatFamily chat_family() const override { return ChatFamily::GraniteDocling; }
    MtpSource mtp_source() const override { return MtpSource::None; }
    void fingerprint(Hasher& h) const override;
    std::string describe() const override;

private:
    GraniteDoclingHparams hp_;
    std::vector<GraniteDoclingLayer> layers_;
    T tok_embd_ = nullptr, output_norm_ = nullptr, output_ = nullptr;
    bool has_vision_weights_ = false;
    GraniteDoclingVisionWeights vision_{};
};

}  // namespace tona
