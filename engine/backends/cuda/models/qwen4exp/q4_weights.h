// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// GPU weight storage, host expert tier, and optional external MtpHead upload for qwen4exp on CUDA.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "backends/cuda/cache_rule/lend_block.h"
#include "backends/cuda/device.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "backends/cuda/offload/expert_seed.h"
#include "backends/cuda/vmm/slot_pool.h"
#include "backends/cuda/weights.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::cuda {

struct DevGR {
    DevBuf norm;    // [n_hc * d] f32
    DevMat down;    // [n_hc * d -> hc_rank]
    DevMat up;      // [hc_rank -> n_hc * d]
    DevMat inject;  // [n_hc * d -> n_hc] (empty on gr_head)
};

struct DevQsa {
    DevMat q, k, v, o;
    DevBuf q_norm, k_norm;
    DevMat idx_q, idx_k;
    DevBuf idx_q_norm, idx_k_norm;
};

struct DevPle {
    DevMat key, value;
    DevBuf conv1d;
    DevBuf norm_key, norm_query, norm_conv;
};

struct Q4DevLayer {
    bool is_qsa = false;
    DevGR gr_attn, gr_ffn;
    DevDeltaNet dn;
    DevQsa qsa;
    DevMoe moe;
    HostLayerExps host_exps;
};

struct Q4DevMtp {
    DevMat eh_proj;
    DevBuf enorm, hnorm;
    DevGR gr_head;
    Q4DevLayer layer;
    DevBuf rope_inv_freq;
    float rope_mscale = 1.0f;
    uint32_t n_expert = 0;
    uint32_t n_used = 0;
};

size_t q4_mtp_weight_bytes(const MtpHead* mtp);
// True when moving pages are enabled and supported on this card and the first `layers` layers share one record stride
bool q4_slot_pool_possible(const Qwen4ExpModel& m, uint32_t layers, size_t& granule, tona::backend::SlotRecord& rec);

class Q4Weights {
public:
    Q4Weights(const Qwen4ExpModel& m, const MtpHead* mtp, const OffloadPlan& plan,
              const Q4SeqLayout* kv_layout = nullptr);

    const DevMat& tok_embd() const { return tok_embd_; }
    const DevMat& output() const { return output_; }
    const DevGR& gr_head() const { return gr_head_; }
    const DevPle& ple() const { return ple_; }
    const std::vector<Q4DevLayer>& layers() const { return layers_; }
    const Q4DevMtp& mtp() const { return mtp_; }
    bool has_mtp_weights() const { return has_mtp_; }
    const double* rope_inv_freq() const { return rope_inv_freq_.as<double>(); }
    float rope_mscale() const { return rope_mscale_; }
    size_t total_bytes() const { return total_bytes_; }
    size_t pinned_bytes() const { return pinned_bytes_; }
    bool experts_pinned() const { return experts_pinned_; }
    int slots_of(size_t l) const {
        if (slot_pool_ && l < slot_pool_layers_) return slot_pool_->slots(l);
        return slots_per_layer_;
    }
    int slots_per_layer() const {
        if (!slot_pool_ || slot_pool_layers_ == 0) return slots_per_layer_;
        int fewest = slot_pool_->slots(0);
        for (size_t l = 1; l < n_layers_; ++l) fewest = std::min(fewest, slots_of(l));
        return fewest;
    }
    SlotPool* slot_pool_mut() const { return slot_pool_.get(); }
    const SlotPool* slot_pool() const { return slot_pool_.get(); }
    // The profile's most picked experts start in the slots (empty without a profile: index order)
    const ExpertSeed& expert_seed() const { return seed_; }
    void ram_tick(bool idle, bool copies_idle);  // pinned experts under RAM pressure (pin/host_exps_tier.h)
    bool resident() const { return resident_; }
    uint8_t* borrow_arena() const { return borrow_arena_.as<uint8_t>(); }
    // The part of the block the prefill borrows; a loan may take the whole block (lend_arena_bytes)
    size_t borrow_arena_bytes() const { return block_.prefill_bytes; }
    size_t lend_arena_bytes() const { return borrow_arena_.bytes(); }
    const LendBlock& lend_block() const { return block_; }
    int borrow_layers() const { return borrow_layers_; }

private:
    uint8_t* arena_take(size_t bytes);
    void alloc_weight_arena(const Qwen4ExpModel& m, const MtpHead* mtp, const OffloadPlan& plan);
    DevMat upload_mat(const TensorInfo& t);
    DevMat upload_mat_mapped(const TensorInfo& t);
    DevMat upload_exps_arena(const TensorInfo& t, int slots, size_t layer);
    DevMat upload_exps_slice(const TensorInfo& t, int slots, uint8_t* dst, size_t layer);
    DevBuf upload_f32(const TensorInfo& t);
    DevGR upload_gr(const GatedResidual& g);
    DevQsa upload_qsa(const Layer& src);
    DevDeltaNet upload_dn(const Layer& src);
    void setup_host_exps(const MoeWeights& src, HostLayerExps& dst, bool pin);
    void finish_host_tier(const Qwen4ExpModel& m, const MtpHead* mtp, const OffloadPlan& plan, PinSet pins,
                          const std::vector<bool>& pin_set);
    void alloc_borrow_arena(const Qwen4ExpModel& m, const OffloadPlan& plan);
    bool start_slot_pool(const Qwen4ExpModel& m, const OffloadPlan& plan, uint32_t layers,
                         const Q4SeqLayout* kv_layout);
    void upload_exps_pool(const MoeWeights& src, DevMoe& dst, size_t layer);
    void upload_rope(uint32_t rope_dims, float rope_base, DevBuf& out_freq, float& out_mscale);
    void upload_mtp(const MtpHead& src, uint32_t rope_dims);

    DevBuf weight_arena_;
    uint8_t* arena_cur_ = nullptr;
    size_t arena_rem_ = 0;
    DevBuf borrow_arena_;
    PinnedBuf upload_stage_;
    DevMat tok_embd_;
    DevMat output_;
    DevGR gr_head_;
    DevPle ple_;
    std::vector<Q4DevLayer> layers_;
    Q4DevMtp mtp_;
    bool has_mtp_ = false;
    DevBuf rope_inv_freq_;
    float rope_mscale_ = 1.0f;
    size_t total_bytes_ = 0;
    size_t pinned_bytes_ = 0;
    bool experts_pinned_ = false;
    int slots_per_layer_ = 0;
    uint32_t n_layers_ = 0;
    std::unique_ptr<SlotPool> slot_pool_;
    uint32_t slot_pool_layers_ = 0;
    ExpertSeed seed_;
    HostExpsTier tier_;
    int borrow_layers_ = 0;
    LendBlock block_;  // the borrowed tail slots and the extra layers of a loan behind them
    bool resident_ = true;
};

}  // namespace tona::cuda
