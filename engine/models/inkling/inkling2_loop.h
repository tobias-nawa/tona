// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Model description for inkling2_loop (Inkling-2-Mini, a looped sparse MoE with attention residuals) read from a GGUF:
// hyperparameters, the tensors of each physical layer with checked shapes, the visit list of the loop and the weight
// plan. 24 physical layers, the core [loop_start, loop_end) runs loop_count times (48 visits per token). A layer has
// windowed or global attention without RoPE (a rank-16 relative-position bias carries the positions), causal short
// convolutions, a depth attention over the block states of the residual stream and a sigmoid-routed MoE without a
// shared expert; the experts have one fused gate+up tensor.
// Reference: llama.cpp src/models/inkling2.cpp and inkling2-loop.cpp, docs/architecture/model-architectures.md.
#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "models/binder.h"
#include "models/blocks.h"
#include "models/model_base.h"

namespace tona {

// One visit of a token through the layers, in execution order. Every backend runs this list; nothing about the loop is
// coded in a forward pass. State (KV cache, convolution histories) is per slot: the layer index for the layers before
// the core and its first pass and for the layers after it, n_layer + (pass - 1) * core + (layer - loop_start) for the
// later passes of the core.
struct Inkling2Visit {
    uint32_t index = 0;         // position in the list
    uint32_t layer = 0;         // physical layer (weights)
    uint32_t slot = 0;          // state slot
    uint32_t pass = 0;          // core pass (0 outside the core)
    bool in_core = false;       // layer in [loop_start, loop_end)
    bool messages = false;      // later pass of the core: the loop controllers blend in the messages of the bank
    bool starts_pass = false;   // first visit of a later pass: the stream restarts from the prelude output, the block
                                // states after the prelude and the output of the previous pass become the bank
    bool pushes_block = false;  // layer % res_block == 0: the input starts a new residual block (it is pushed to the
                                // block list and the attention output stands alone)
};

struct Inkling2Hparams {
    uint32_t n_layer = 0;     // physical layers (24)
    uint32_t d = 0;           // 2304
    uint32_t vocab = 0;       // rows of token_embd and output (201,024, padded)
    uint32_t vocab_real = 0;  // tokens of the tokenizer (200,058); output rows beyond it are never read
    float rms_eps = 0;
    uint32_t native_context = 0;

    uint32_t n_head = 0, n_head_kv = 0, head_dim = 0;  // 24, 8, 128
    uint32_t window = 0;                               // 1024: the window of the local layers
    std::vector<bool> local;                           // per layer: sliding window (else global)
    uint32_t conv = 0;                                 // 4: taps of the short convolutions
    uint32_t rel = 0, rel_extent = 0;                  // 16, 1024: relative bias rank and table length
    float qk_clip = 0, rel_clip = 0;                   // L2 clip thresholds (22.63, 8.0)
    uint32_t log_floor = 0;                            // 8192
    float log_alpha = 0;                               // 0.1
    uint32_t res_block = 0;                            // 6: visits per block of the depth attention
    float final_softcap = 0;                           // 30

    // MoE: sigmoid scores, top n_used by score + bias, weights normalized to sum 1, times expert_scale; SITU activation
    uint32_t n_expert = 0, n_used = 0, expert_ff = 0;  // 128, 8, 1152
    float expert_scale = 0;                            // 8.0
    float situ_gate = 0, situ_up = 0;                  // 4.0, 25.0

    // Loop
    uint32_t loop_start = 0, loop_end = 0, loop_count = 0, gate_rank = 0;  // 6, 18, 3, 64

    bool is_local(uint32_t l) const { return local[l]; }
    uint32_t n_visits() const {
        if (loop_count <= 1 || loop_end <= loop_start) return n_layer;
        const uint64_t core = static_cast<uint64_t>(loop_end) - loop_start;
        const uint64_t total = static_cast<uint64_t>(n_layer) + static_cast<uint64_t>(loop_count - 1) * core;
        if (total > std::numeric_limits<uint32_t>::max())
            throw std::overflow_error("Inkling2Hparams::n_visits exceeds uint32_t");
        return static_cast<uint32_t>(total);
    }
    // Physical layer of visit v (0-based, in execution order)
    uint32_t layer_of_visit(uint32_t v) const;
    // Pass of visit v: the index of the core pass, 0 for the layers before and after the core
    uint32_t pass_of_visit(uint32_t v) const;
    // The visits of one token in execution order (n_visits entries)
    std::vector<Inkling2Visit> schedule() const;
    // Visits of global layers: the layers that keep a KV cache over the whole context
    uint32_t n_global_visits() const;
};

// The four cross-pass controllers of a core layer: inputs of Q, K, V and the MoE
struct Inkling2Loop {
    T msg_query = nullptr;  // [d, 4]
    T down[4] = {}, gain[4] = {}, forget[4] = {};
};

struct Inkling2Layer {
    bool local = true;
    // Attention: SWA layers have one input norm; global layers one each for Q, K and V and the dynamic taps
    T attn_norm = nullptr, q_inp_norm = nullptr, k_inp_norm = nullptr, v_inp_norm = nullptr;
    T q = nullptr, k = nullptr, v = nullptr, o = nullptr, gate = nullptr;
    T q_clip = nullptr, sink = nullptr, rel = nullptr, rel_bias = nullptr, rel_clip = nullptr;
    T k_conv = nullptr, v_conv = nullptr, post_conv = nullptr, ffn_post_conv = nullptr;
    T k_conv_proj = nullptr, v_conv_proj = nullptr;  // global layers only
    T attn_res_query = nullptr;                      // null in layer 0
    T ffn_res_query = nullptr;
    T ffn_norm = nullptr;
    // gate_exps holds the fused tensor [d, 2 * expert_ff, n_expert]: gate rows first, then up rows; up_exps stays null
    MoeWeights moe;
    Inkling2Loop loop;  // core layers only (loop.msg_query null elsewhere)
};

class Inkling2LoopModel final : public ModelBase, public MoeModel {
public:
    static constexpr ArchId ARCH = ArchId::Inkling2Loop;

    // Checks the architecture, the hyperparameters and the shape of every tensor; throws on a mismatch or a tensor the
    // description does not know.
    explicit Inkling2LoopModel(const std::string& path) : Inkling2LoopModel(Gguf(path)) {}
    explicit Inkling2LoopModel(Gguf&& gguf);

    const Inkling2Hparams& hp() const { return hp_; }
    const std::vector<Inkling2Layer>& layers() const { return layers_; }
    T tok_embd() const { return tok_embd_; }
    T tok_embd_norm() const { return tok_embd_norm_; }
    T output_norm() const { return output_norm_; }
    T output_res_query() const { return output_res_query_; }
    T output() const { return output_; }

    WeightPlan plan() const override;
    const MoeModel* as_moe() const override { return this; }
    // The physical layers: weights are shared by the visits, so the expert caches are per physical layer
    MoeShape moe_shape() const override;
    const MoeWeights& moe_weights(uint32_t layer) const override { return layers_[layer].moe; }
    // The router of the next layer on this layer's input is no prediction: the depth mix lies in between
    bool predicts_next_router() const override { return false; }
    T embedding_table() const override { return tok_embd_; }
    T lm_head() const override { return output_; }
    ChatFamily chat_family() const override { return ChatFamily::Inkling; }
    MtpSource mtp_source() const override { return MtpSource::None; }
    DrafterSupport drafters() const override { return {true, false}; }
    // One state per visit, and the state after the output norm at index n_visits (the last tap of DSpark)
    uint32_t drafter_taps() const override { return hp_.n_visits() + 1; }
    void fingerprint(Hasher& h) const override;
    std::string describe() const override;
    std::string_view default_task() const override { return "coding"; }

private:
    Inkling2Hparams hp_;
    std::vector<Inkling2Layer> layers_;
    T tok_embd_ = nullptr, tok_embd_norm_ = nullptr, output_norm_ = nullptr, output_res_query_ = nullptr,
      output_ = nullptr;
};

}  // namespace tona
