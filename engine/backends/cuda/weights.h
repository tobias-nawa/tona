// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// GPU weight storage and host expert tier (pinned RAM or GGUF mmap) for qwen35moe on CUDA.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "backends/cuda/cache_rule/lend_block.h"
#include "backends/cuda/device.h"
#include "backends/cuda/offload/expert_seed.h"
#include "backends/cuda/pin/host_exps_tier.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/vmm/slot_pool.h"
#include "models/qwen35moe/qwen35moe.h"

namespace tona::cuda {

// Whether the Ornith slots can sit on pages of the pool on this card: the card maps pages, the system allows it
// (pool_support.h), nothing turned it off, and the layers up to `layers` share one record size. Fills the card's
// granule and the record.
bool slot_pool_possible(const Qwen35MoeModel& m, uint32_t layers, size_t& granule, tona::backend::SlotRecord& rec);

struct DevMat {
    DevBuf buf;
    PinnedBuf host_buf;
    uint8_t* ext_ptr = nullptr;
    uint32_t type = 0;
    int64_t k = 0;
    int64_t out_rows = 0;
    int64_t row_bytes = 0;
    int64_t exp_bytes = 0;

    const uint8_t* ptr() const { return ext_ptr ? ext_ptr : buf.as<uint8_t>(); }
    uint8_t* mut_ptr() const { return ext_ptr ? ext_ptr : buf.as<uint8_t>(); }
};

struct DevDeltaNet {
    DevMat qkv, gate, beta, alpha, ssm_out;
    DevBuf conv1d;    // [ch, K] f32
    DevBuf dt_bias;   // [v_heads] f32
    DevBuf a_log;     // [v_heads] f32
    DevBuf ssm_norm;  // [head_dim] f32
};

struct DevAttn {
    DevMat q, k, v, o;
    DevBuf q_norm;  // [head_dim] f32
    DevBuf k_norm;  // [head_dim] f32
};

struct HostLayerExps {
    PinnedBuf pin_gate, pin_up, pin_down;
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
    uint32_t t_gate = 0, t_up = 0, t_down = 0;
    int64_t gate_eb = 0, up_eb = 0, down_eb = 0;
};

struct DevMoe {
    DevMat router;
    DevMat gate_exps, up_exps, down_exps;  // holds slots_per_layer experts (all n_expert when resident)
    DevBuf shexp_gate_inp;                 // [d] f32
    DevMat shexp_gate, shexp_up, shexp_down;
};

struct DevLayer {
    Qwen35LayerKind kind = Qwen35LayerKind::DeltaNet;
    DevBuf attn_norm;       // [d] f32
    DevBuf post_attn_norm;  // [d] f32
    DevDeltaNet dn;
    DevAttn attn;
    DevMoe moe;
    HostLayerExps host_exps;
};

struct DevMtp {
    DevMat eh_proj;
    DevBuf enorm;
    DevBuf hnorm;
    DevBuf shared_head_norm;
    DevLayer layer;
};

class Weights {
public:
    // `kv_layout`: cache row layout of the sequence; the pool counts the plan's cache pages with it
    Weights(const Qwen35MoeModel& m, const OffloadPlan& plan, const SeqLayout* kv_layout = nullptr);

    const DevMat& tok_embd() const { return tok_embd_; }
    const DevBuf& output_norm() const { return output_norm_; }
    const DevMat& output() const { return output_; }
    const std::vector<DevLayer>& layers() const { return layers_; }
    std::vector<DevLayer>& mut_layers() { return layers_; }
    const DevMtp& mtp() const { return mtp_; }
    bool has_mtp_weights() const { return has_mtp_; }
    const double* rope_inv_freq() const { return rope_inv_freq_.as<double>(); }
    float rope_mscale() const { return rope_mscale_; }
    size_t total_bytes() const { return total_bytes_; }
    size_t pinned_bytes() const { return pinned_bytes_; }
    bool experts_pinned() const { return experts_pinned_; }
    // Expert slots of layer `l`: the same in every layer until the pool shares pages unevenly
    // (core/memory/page_split.h)
    int slots_of(size_t l) const {
        if (slot_pool_ && l < slot_pool_layers_) return slot_pool_->slots(l);  // the pool's pages move while it runs
        return layer_slots_.empty() ? slots_per_layer_ : layer_slots_[l];
    }
    // The pool of pages the slots and the caches share (null: the arenas of today); the runner moves pages in it
    SlotPool* slot_pool_mut() const { return slot_pool_.get(); }
    // The fewest slots of any layer: what a start reports and what a pass can count on everywhere
    int slots_per_layer() const {
        int fewest = slots_per_layer_;
        for (size_t l = 0; l < layer_slots_.size(); ++l) fewest = l == 0 ? slots_of(0) : std::min(fewest, slots_of(l));
        return fewest;
    }
    // The profile's most picked experts start in the slots (empty without a profile: index order)
    const ExpertSeed& expert_seed() const { return seed_; }
    bool resident() const { return resident_; }
    const SlotPool* slot_pool() const { return slot_pool_.get(); }
    uint8_t* borrow_arena() const { return borrow_arena_.as<uint8_t>(); }
    // The part of the block the prefill borrows; a loan may take the whole block (lend_arena_bytes)
    size_t borrow_arena_bytes() const { return block_.prefill_bytes; }
    size_t lend_arena_bytes() const { return borrow_arena_.bytes(); }
    const LendBlock& lend_block() const { return block_; }
    int borrow_layers() const { return borrow_layers_; }
    int borrow_pool_layers() const { return borrow_pool_layers_; }
    // Pinned experts back to the system under RAM pressure, and again when it is gone (pin/host_exps_tier.h)
    void ram_tick(bool idle, bool copies_idle);

private:
    uint8_t* arena_take(size_t bytes);
    void alloc_weight_arena(const Qwen35MoeModel& m, const OffloadPlan& plan);
    DevMat upload_mat(const TensorInfo& t);
    DevMat upload_mat_mapped(const TensorInfo& t);
    // Expert slots on pages of the pool (weights_pool.cu): the layers before `layers` get a range each
    void upload_layer_exps(const Qwen35MoeModel& m, uint32_t l, uint32_t borrow_first, DevLayer& dl, bool pinned);
    bool start_slot_pool(const Qwen35MoeModel& m, const OffloadPlan& plan, uint32_t layers, const SeqLayout* kv_layout);
    void upload_exps_pool(const MoeWeights& src, DevMoe& dst, size_t layer);
    DevMat upload_exps_arena(const TensorInfo& t, int slots, size_t layer);
    DevMat upload_exps_slice(const TensorInfo& t, int slots, uint8_t* dst, size_t layer);
    DevBuf upload_f32(const TensorInfo& t);
    void setup_host_exps(const MoeWeights& src, HostLayerExps& dst, bool pin);
    void finish_host_tier(const Qwen35MoeModel& m, const OffloadPlan& plan, PinSet pins,
                          const std::vector<bool>& pin_set);
    void upload_mtp(const Qwen35Mtp& src);
    void alloc_borrow_arena(const Qwen35MoeModel& m, const OffloadPlan& plan);

    DevMat tok_embd_;
    DevBuf output_norm_;
    DevMat output_;
    DevBuf borrow_arena_;
    DevBuf weight_arena_;  // every dense tensor and expert arena in one allocation (the driver pads each cudaMalloc)
    uint8_t* arena_cur_ = nullptr;
    size_t arena_rem_ = 0;
    int arena_misses_ = 0;  // tensors that did not fit the sized arena and were allocated alone
    PinnedBuf upload_stage_;
    std::vector<DevLayer> layers_;
    DevMtp mtp_;
    bool has_mtp_ = false;
    DevBuf rope_inv_freq_;
    float rope_mscale_ = 1.0f;
    size_t total_bytes_ = 0;
    size_t pinned_bytes_ = 0;
    bool experts_pinned_ = false;
    int slots_per_layer_ = 0;
    std::unique_ptr<SlotPool> slot_pool_;  // the slots of the layers before the borrowed block, when pages move
    double upload_s_pool_ = 0.0, upload_s_arena_ = 0.0;  // seconds of the slot uploads, for the start log
    uint32_t slot_pool_layers_ = 0;                      // layers 0 .. n-1 have a range in the pool
    std::vector<int> layer_slots_;                       // per layer; empty: slots_per_layer_ in every layer
    ExpertSeed seed_;
    HostExpsTier tier_;
    int borrow_layers_ = 0;
    LendBlock block_;  // the borrowed tail slots and the extra layers of a loan behind them
    int borrow_pool_layers_ = 0;
    bool resident_ = true;
};

}  // namespace tona::cuda
