// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// GPU and host expert weight storage for Kolibri 1.1 (kolibri1) on CUDA using a contiguous VRAM arena.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/cuda/cache_rule/lend_block.h"
#include "backends/cuda/device.h"
#include "backends/cuda/models/kolibri1/plan.h"
#include "backends/cuda/weights.h"
#include "models/kolibri1/kolibri1.h"

namespace tona::cuda::kolibri {

struct KolibriDevAttn {
    DevMat q, k, v, o;
    DevBuf q_norm, k_norm;
    bool owns_kv = true;
};

struct KolibriHostMoeExps {
    uint32_t t_gate = 0, t_up = 0, t_down = 0;
    int64_t gate_eb = 0, up_eb = 0, down_eb = 0;
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
};

struct KolibriDevMoe {
    DevMat router;
    DevBuf router_bias;
    DevMat gate_exps, up_exps, down_exps;
    DevMat shexp_gate, shexp_up, shexp_down;
    KolibriHostMoeExps host_exps;
    int slots = 0;
};

struct KolibriDevLayer {
    DevBuf attn_norm, post_attn_norm, ffn_norm, post_ffn_norm;
    KolibriDevAttn attn;
    DevMat dense_gate, dense_up, dense_down;
    KolibriDevMoe moe;
    bool is_window = false;
    bool is_moe = false;
    int moe_ord = -1;
};

class KolibriWeights {
public:
    KolibriWeights(const Kolibri1Model& m, const KolibriOffloadPlan& plan);

    const DevMat& tok_embd() const { return tok_embd_; }
    const DevBuf& output_norm() const { return output_norm_; }
    const DevMat& output() const { return output_; }
    const std::vector<KolibriDevLayer>& layers() const { return layers_; }
    const KolibriOffloadPlan& plan() const { return plan_; }
    bool resident() const { return plan_.base.resident; }
    int slots_per_layer() const { return plan_.base.slots_per_layer; }
    size_t total_bytes() const { return vram_bytes_; }
    size_t pinned_bytes() const { return pinned_bytes_; }
    // The expert slots of the last layers sit in their own block that the page reader may borrow between passes
    // (Backend::lend_scratch); empty when the weights are resident or no loan was planned
    void* borrow_arena() const { return borrow_arena_.raw(); }
    size_t lend_arena_bytes() const { return block_.total_bytes; }
    const LendBlock& lend_block() const { return block_; }
    void ram_tick(bool idle, bool copies_idle);  // pinned experts under RAM pressure (pin/host_exps_tier.h)

private:
    size_t measure_arena(const Kolibri1Model& m) const;
    void upload_mat(const TensorInfo& t, size_t& off, DevMat& out);
    void upload_f32(const TensorInfo& t, size_t& off, DevBuf& out);
    void upload_exps(const TensorInfo& t, int slots, uint8_t* base, size_t& off, DevMat& out);
    void plan_lend_block(const Kolibri1Model& m);
    bool in_block(uint32_t l) const {
        return block_.total_bytes > 0 && static_cast<int>(l) >= block_.first - block_.extra;
    }
    void upload_layer(const Kolibri1Model& m, uint32_t l, size_t& off);
    void setup_host_experts(const Kolibri1Model& m);
    void point_host_exps(const Kolibri1Model& m, uint32_t l, bool pinned);

    KolibriOffloadPlan plan_;
    DevBuf arena_;
    DevBuf borrow_arena_;  // the slots of the layers in block_
    LendBlock block_;
    PinnedBuf stage_buf_;
    PinnedBuf tok_embd_host_;
    std::vector<PinnedBuf> host_blk_;  // per MoE layer: its pinned experts, empty when given back or never pinned
    HostExpsTier tier_;
    bool pinned_any_ = false, all_pinned_ = false;
    DevMat tok_embd_;
    DevBuf output_norm_;
    DevMat output_;
    std::vector<KolibriDevLayer> layers_;
    size_t vram_bytes_ = 0;
    size_t pinned_bytes_ = 0;
};

}  // namespace tona::cuda::kolibri
