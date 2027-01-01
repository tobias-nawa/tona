// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU reference of the forward pass: one token at a time, weights dequantized row by row, math in F32 (dot products in
// double). Slow and simple; the oracle for the GPU kernels. One Oracle per architecture (ref_<arch>.cpp), each
// composing the operations of ref_ops.h: the operations are shared, the layer sequence is the architecture's own.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "models/model_base.h"

namespace tona::ref {

// Intermediate values of a step, for layer-by-layer comparisons
struct Trace {
    std::vector<std::vector<float>> residual;      // after each layer, the whole residual (Coder: [n_hc x d])
    std::vector<std::vector<float>> residual_mid;  // Ornith, Ministral: after the mixer of each layer, before its MLP
    std::vector<std::vector<int>> experts;         // chosen experts per layer
    // Inkling, input: the experts to run per visit instead of the router's choice, so that a test can follow the
    // routing of a backend (near-tie flips then cannot send the two paths apart); routed_experts is what the router
    // chose itself, filled when forced_experts is set
    std::vector<std::vector<int>> forced_experts, routed_experts;
    // Inkling, output per visit: the router's keys (sigmoid of the logit plus the bias, as the top-k sorts them) and
    // the gap between the n_used-th and the next key, the margin a flip has to cross
    std::vector<std::vector<float>> router_key;
    std::vector<float> router_margin;
    // Test only (Ministral, Coder, Qwen4, Ornith, Bolt): if set, layer l > 0 starts from forced_residual[l - 1] instead
    // of its own output of layer l - 1, so that a backend's layer can be compared on the input that the backend itself
    // had, without the drift of the layers before it adding up. Its KV of layer l is then built from that input too.
    std::vector<std::vector<float>> forced_residual;
    // Per layer, the MoE block's input and its two parts (routed experts, shared expert with its gate); filled only if
    // want_moe is set: the data a draft-side helper is distilled from
    bool want_moe = false;
    std::vector<std::vector<float>> moe_x, moe_routed, moe_shared;
    std::vector<float> router_gap;  // per layer (Coder, Qwen4): logit k minus logit k + 1 of the chosen experts,
                                    // relative to the largest
    // Named intermediate tensors ("l_out-<slot>", llama.cpp's cb names), filled only if want_named is set: the data of
    // the block-wise comparison against another engine (Inkling oracle)
    // The visits of a step in execution order as the oracle ran them (Inkling): the check of the shared schedule
    struct Visit {
        uint32_t layer, slot, pass;
        bool messages, starts_pass, pushed_block;
    };
    std::vector<Visit> visits;
    bool want_named = false;
    std::vector<std::pair<std::string, std::vector<float>>> named;
    void note(const char* name, uint32_t slot, const std::vector<float>& v) {
        if (want_named) named.emplace_back(std::string(name) + "-" + std::to_string(slot), v);
    }
};

// Cheaper pass of the same model for self-speculative drafting: only the layers with keep[l] set run (the others
// leave the residual untouched and keep their state), and each kept layer routes to n_used experts (0 = the model's
// own number; -1: no routed experts, the shared expert only). An empty keep runs every layer.
// A trained dense FFN per layer that stands in for the routed experts (whole: for the whole MoE block, shared expert
// included) in the draft pass; SwiGLU, weights [h][d], [h][d], [d][h] in F32 (the format of cpu/ref_helper.h)
struct Helper {
    int64_t h = 0;
    bool whole = false;
    std::vector<std::vector<float>> gate, up, down;  // per layer
};

struct DraftPass {
    std::vector<uint8_t> keep;
    int n_used = 0;
    std::shared_ptr<const Helper> helper;  // set: the routed experts are replaced by it (n_used is ignored)
};

// The state of a sequence at one position, to rewind to after a draft
struct Snapshot {
    virtual ~Snapshot() = default;
};

class Oracle {
public:
    virtual ~Oracle() = default;

    // One token at the next position; returns the logits [vocab]
    virtual std::vector<float> step(int32_t token, Trace* trace = nullptr) = 0;
    // One external embedding row [width] (such as a vision row from set_image_rows) at the next position
    virtual std::vector<float> step_image_row(const float* /*row*/, int /*width*/, Trace* /*trace*/ = nullptr) {
        throw std::runtime_error("this CPU reference does not accept external embedding rows");
    }
    virtual bool supports_image_rows() const { return false; }
    virtual int64_t pos() const = 0;
    virtual void reset() = 0;
    // Positions the oracle can hold (the model's native context; 0 if the GGUF does not say)
    virtual int64_t max_ctx() const = 0;

    // Draft pass for the steps that follow (an empty DraftPass restores the full model); oracles without a layer
    // structure to skip refuse
    virtual void set_draft(const DraftPass&) { throw std::runtime_error("this CPU reference has no draft pass"); }
    virtual std::unique_ptr<Snapshot> snapshot() const {
        throw std::runtime_error("this CPU reference has no snapshot");
    }
    virtual void restore(const Snapshot&) { throw std::runtime_error("this CPU reference has no snapshot"); }
};

using OracleFactory = std::function<std::unique_ptr<Oracle>(const ModelBase&)>;
void register_oracle(ArchId id, OracleFactory factory);
// Generated by CMake from engine/models/ref/register_all.cpp.in; invoked once on demand by make_oracle().
void register_builtin_oracles();

// The oracle of the model's architecture; throws if there is none yet. The model must outlive it.
std::unique_ptr<Oracle> make_oracle(const ModelBase& m);

}  // namespace tona::ref
