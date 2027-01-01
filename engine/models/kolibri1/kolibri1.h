// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Model description for kolibri1 (Kolibri 1.1, 75B-A3.4B, German and English) read from a GGUF: hyperparameters, the
// tensors of each layer with checked shapes and the weight plan. Layers 0 and 1 have a dense SwiGLU FFN, the other 48 a
// routed MoE (384 experts, top 6, sigmoid router with a selection bias, weights not renormalized) plus a shared expert
// without a gate. Attention: 48 Q / 4 KV heads of 128, per-head QK RMSNorm. 40 layers attend to a 513-token window with
// RoPE; 10 layers (the indexed ones, NoPE) attend to the 2,048 best keys the indexer selects plus 8 sink and 128 recent
// keys, on K/V rounded to NVFP4, and 6 of them read the K/V of an earlier layer. Sandwich norms: every sub-block output
// is normalized before it joins the residual. Reference: Transformers modeling_kolibri1_1.py (5.24.1), llama.cpp PR
// 32891, research/77-kolibri-port.md.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "models/binder.h"
#include "models/blocks.h"
#include "models/model_base.h"

namespace tona {

struct Kolibri1Hparams {
    uint32_t n_layer = 0;  // 50
    uint32_t d = 0;        // 2560
    uint32_t vocab = 0;    // 128,000
    float rms_eps = 0;
    uint32_t native_context = 0;  // 262,144

    uint32_t n_head = 0, n_head_kv = 0, head_dim = 0;  // 48, 4, 128
    float rope_base = 0;                               // 10,000; all head_dim dims, NeoX pairing, window layers only
    uint32_t window = 0;                               // 513: the 512 positions before a token plus the token

    uint32_t n_dense = 0, dense_ff = 0;                                     // 2 leading dense layers, ff 3,584
    uint32_t n_expert = 0, n_expert_used = 0, expert_ff = 0, shexp_ff = 0;  // 384, 6, 512, 512

    // The indexed layers: the best index_topk keys, the first n_sink and the last n_recent always. For contexts of
    // more than pool_blocks * pool_block keys a pool layer first keeps the best pool_blocks blocks of pool_block keys
    uint32_t index_topk = 0, pool_block = 0, pool_blocks = 0;  // 2,048, 16, 1,024
    static constexpr uint32_t N_SINK = 8, N_RECENT = 128;      // not in the GGUF; the converter refuses other values

    // Per layer: window or indexed attention, whether the layer scores a new pool, whose K/V it reads
    std::vector<uint8_t> is_window, is_pool_source;
    std::vector<uint32_t> kv_source;

    bool owns_kv(uint32_t l) const { return kv_source[l] == l; }
    bool is_moe(uint32_t l) const { return l >= n_dense; }
    AttentionDims attention() const { return {d, n_head, n_head_kv, head_dim, false, true, 0, 0}; }
    MoeDims moe() const { return {d, n_expert, expert_ff, shexp_ff, true, false, 0, true}; }
};

struct Kolibri1Layer {
    T attn_norm = nullptr;       // before the attention
    T post_attn_norm = nullptr;  // on the attention output (post_attention_norm in the file)
    T ffn_norm = nullptr;        // before the FFN or MoE
    T post_ffn_norm = nullptr;   // on its output (post_ffw_norm in the file)
    // q is always bound; k, v and k_norm are null in a layer that reads the K/V of another one
    GatedAttentionWeights attn;
    T dense_gate = nullptr, dense_up = nullptr, dense_down = nullptr;  // layers below n_dense
    MoeWeights moe;                                                    // the others
};

class Kolibri1Model final : public ModelBase, public MoeModel {
public:
    static constexpr ArchId ARCH = ArchId::Kolibri1;

    // Checks the architecture, the hyperparameters and the shape of every tensor; throws on a mismatch or on a tensor
    // the description does not know.
    explicit Kolibri1Model(const std::string& path) : Kolibri1Model(Gguf(path)) {}
    explicit Kolibri1Model(Gguf&& gguf);

    const Kolibri1Hparams& hp() const { return hp_; }
    const std::vector<Kolibri1Layer>& layers() const { return layers_; }
    T tok_embd() const { return tok_embd_; }
    T output_norm() const { return output_norm_; }
    T output() const { return output_; }

    WeightPlan plan() const override;
    const MoeModel* as_moe() const override { return this; }
    MoeShape moe_shape() const override;
    const MoeWeights& moe_weights(uint32_t ordinal) const override { return layers_[hp_.n_dense + ordinal].moe; }
    // The two dense layers come first and have no experts
    uint32_t n_blocks() const override { return hp_.n_layer; }
    uint32_t moe_block(uint32_t ordinal) const override { return hp_.n_dense + ordinal; }
    int moe_ordinal(uint32_t block) const override { return block < hp_.n_dense ? -1 : (int)(block - hp_.n_dense); }
    bool has_kv(uint32_t block) const override { return hp_.owns_kv(block); }
    T embedding_table() const override { return tok_embd_; }
    T lm_head() const override { return output_; }
    ChatFamily chat_family() const override { return ChatFamily::Kolibri; }
    MtpSource mtp_source() const override { return MtpSource::None; }
    void fingerprint(Hasher& h) const override;
    std::string describe() const override;
    std::string_view default_task() const override { return "knowledge"; }

private:
    Kolibri1Hparams hp_;
    std::vector<Kolibri1Layer> layers_;
    T tok_embd_ = nullptr, output_norm_ = nullptr, output_ = nullptr;
};

}  // namespace tona
