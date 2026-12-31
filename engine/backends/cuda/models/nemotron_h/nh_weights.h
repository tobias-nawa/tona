// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// GPU and pinned host weight storage for nemotron_h_moe (Bolt 74B) using two contiguous VRAM arenas.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "backends/cuda/cache_rule/lend_block.h"
#include "backends/cuda/device.h"
#include "backends/cuda/models/nemotron_h/nh_plan.h"
#include "backends/cuda/offload/expert_seed.h"
#include "backends/cuda/vmm/slot_pool.h"
#include "backends/cuda/weights.h"
#include "models/nemotron_h/nemotron_h_moe.h"

namespace tona::cuda {

struct NhDevMamba {
    DevMat in_proj, out_proj;
    DevBuf conv1d, conv1d_bias, dt_bias, a, dskip, norm;
    float in_scale = 1.0f;
    float out_scale = 1.0f;
};

struct NhDevAttn {
    DevMat q, k, v, o;
    uint32_t n_kv = 0;
};

struct NhHostMoeExps {
    uint32_t t_up = 0, t_down = 0;
    int64_t up_rb = 0, down_rb = 0;
    int64_t up_eb = 0, down_eb = 0;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
};

struct NhDevMoe {
    DevMat router, latent_down, latent_up, shexp_up, shexp_down;
    DevMat up_exps, down_exps;
    DevBuf router_bias;
    NhHostMoeExps host_exps;
    uint32_t n_expert = 0, n_used = 0, expert_ff = 0;
    int slots = 0;
};

struct NhDevLayer {
    BoltBlockKind kind = BoltBlockKind::Mamba2;
    DevBuf attn_norm;
    NhDevMamba ssm;
    NhDevAttn attn;
    NhDevMoe moe;
    int moe_idx = -1;
};

bool nh_slot_pool_possible(const NemotronHMoeModel& m, size_t& granule);

class NhWeights {
public:
    NhWeights(const NemotronHMoeModel& m, const NhOffloadPlan& plan, const NhSeqLayout* kv_layout = nullptr);

    const DevMat& tok_embd() const { return tok_embd_; }
    const DevBuf& output_norm() const { return output_norm_; }
    const DevMat& output() const { return output_; }
    const std::vector<NhDevLayer>& layers() const { return layers_; }
    // The profile's most picked experts start in the slots, per MoE block (empty without a profile: index order)
    const ExpertSeed& expert_seed() const { return seed_; }
    const std::vector<uint32_t>& moe_blocks() const { return moe_blocks_; }
    const NhOffloadPlan& plan() const { return plan_; }
    bool resident() const { return plan_.base.resident; }
    int slots_of(size_t moe_idx) const {
        if (slot_pool_ && moe_idx < slot_pool_layers_) return slot_pool_->slots(moe_idx);
        return plan_.moe[moe_idx].slots;
    }
    int min_slots() const {
        if (!slot_pool_ || slot_pool_layers_ == 0) return plan_.base.slots_per_layer;
        int fewest = slot_pool_->slots(0);
        for (size_t i = 1; i < plan_.moe.size(); ++i) fewest = std::min(fewest, slots_of(i));
        return fewest;
    }
    SlotPool* slot_pool_mut() const { return slot_pool_.get(); }
    const SlotPool* slot_pool() const { return slot_pool_.get(); }
    size_t total_bytes() const { return vram_bytes_; }
    size_t pinned_bytes() const { return pinned_bytes_; }
    bool experts_pinned() const { return pinned_any_; }
    void ram_tick(bool idle, bool copies_idle);  // pinned experts under RAM pressure (pin/host_exps_tier.h)
    void* borrow_ptr() const { return borrow_arena_.raw(); }
    // The part of the block the prefill borrows; a loan may take the whole block (lend_bytes)
    size_t borrow_bytes() const { return block_.prefill_bytes; }
    size_t lend_bytes() const { return borrow_arena_.bytes(); }
    const LendBlock& lend_block() const { return block_; }
    int borrow_layers() const { return borrow_layers_; }

private:
    static size_t align_up(size_t v) { return (v + 255) & ~size_t{255}; }
    void stage_h2d(uint8_t* dst, const void* src, size_t bytes);
    void upload_arena_mat(const TensorInfo& t, size_t& off, DevMat& out);
    void upload_arena_f32(const TensorInfo& t, size_t& off, DevBuf& out);
    void bind_expert_arena(const TensorInfo& t, int slots, uint8_t* base, size_t& off, DevMat& out,
                           const std::vector<int>& slot_experts);
    bool resident_or_empty(uint32_t pool_moe_layers) const { return resident() || pool_moe_layers == 0; }
    bool start_slot_pool(const NemotronHMoeModel& m, uint32_t pool_moe_layers, const NhSeqLayout* kv_layout);
    void upload_moe_pool(const NemotronLayer& src, size_t moe_idx, NhDevMoe& dst);
    size_t measure_weight_arena(const NemotronHMoeModel& m) const;
    void alloc_borrow_arena(const NemotronHMoeModel& m);
    void upload_mamba(const Mamba2Weights& src, size_t& off, NhDevMamba& dst);
    void upload_attn(const GatedAttentionWeights& src, uint32_t n_kv, size_t& off, NhDevAttn& dst);
    void upload_moe(const NemotronLayer& src, int moe_idx, size_t& w_off, size_t& b_off, NhDevMoe& dst);
    void pin_host_experts(const NemotronHMoeModel& m);
    void point_host_exps(const NemotronHMoeModel& m, uint32_t blk, bool pinned);

    NhOffloadPlan plan_;
    std::unique_ptr<SlotPool> slot_pool_;
    uint32_t slot_pool_layers_ = 0;
    DevBuf weight_arena_;
    DevBuf borrow_arena_;
    int borrow_layers_ = 0;
    LendBlock block_;  // the borrowed tail slots and the extra layers of a loan behind them
    DevMat tok_embd_;
    PinnedBuf tok_embd_host_;
    DevBuf output_norm_;
    DevMat output_;
    std::vector<NhDevLayer> layers_;
    std::vector<uint32_t> moe_blocks_;
    ExpertSeed seed_;
    std::vector<PinnedBuf> host_blk_;  // per MoE block: its pinned experts, empty when given back or never pinned
    HostExpsTier tier_;
    bool pinned_any_ = false, all_pinned_ = false;
    PinnedBuf stage_buf_;
    size_t vram_bytes_ = 0;
    size_t pinned_bytes_ = 0;
};

}  // namespace tona::cuda
