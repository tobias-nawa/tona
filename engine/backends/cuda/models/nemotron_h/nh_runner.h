// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA pass runner for nemotron_h_moe (Bolt 74B: Mamba-2 + GQA + uneven Latent MoE), resident & offloaded.
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/models/nemotron_h/nh_plan.h"
#include "backends/cuda/models/nemotron_h/nh_seq.h"
#include "backends/cuda/models/nemotron_h/nh_weights.h"
#include "backends/cuda/plan.h"
#include "core/backend.h"
#include "core/memory/slot_life.h"
#include "models/nemotron_h/nemotron_h_moe.h"

namespace tona::cuda {

namespace kern {
struct MatvecArgs;
}

// How the KV cache is held: the cells of every attention layer in VRAM (the rest in pinned RAM) and the row format
struct NhKvOptions {
    int64_t hot = INT64_MAX;
    bool int8 = false;  // int8 rows (models/kv_int8.h) instead of F16 tensors
};

class NhRunner {
public:
    NhRunner(const DeviceInfo& dev, const NhWeights& w, const NemotronHMoeModel& m, int64_t max_ctx, int seqs,
             const NhKvOptions& kv = {});

    const float* forward(const int* slots, const int* n, int k, const int32_t* tok, bool backup);
    void commit(int m);
    void reset();
    void recover();

    void save_state();
    void load_state();
    void stash(backend::HostSnap& out) const;
    void stash_head(backend::HostSnap& out) const;
    std::vector<size_t> stash_plane_bytes() const;
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const;
    size_t stash_bytes() const;
    void unstash(const backend::HostSnap& in);
    bool snap_fits(const backend::HostSnap& in) const;

    // Inputs of these layers go to feat ([8][layers * d]) on every pass (drafter features); before the first pass
    void set_feature_taps(float* feat, const std::vector<int64_t>& layers);
    NhOffloadEngine* offload_engine() { return offload_.get(); }
    cudaStream_t stream() const { return stream_.get(); }
    NhSeqState& cur_mut() { return slots_[cur_slot_]; }
    bool ensure_kv_capacity(int slot, int64_t needed_pos);  // true: reallocated (the graphs of the slot are reset)
    bool kv_reserve(int64_t positions);                     // between passes: false when the memory is not there
    bool kv_fits(int s, int64_t positions) const;           // read-only form of kv_reserve for the slot s

    int seqs() const { return static_cast<int>(slots_.size()); }
    int slot() const { return cur_slot_; }
    // use_slot allocates the storage of a slot that holds none yet; deactivate_slot gives it back (slot 0 stays)
    void use_slot(int s);
    bool slot_active(int s) const { return life_.active(s); }
    bool deactivate_slot(int s);
    const NhSeqState& cur() const { return slots_[cur_slot_]; }
    const NhSeqState& at(int s) const { return slots_[s]; }
    const NhSeqLayout& layout() const { return layout_; }
    // Pinned host memory of the cold cells of all sequences
    size_t kv_cold_bytes() const {
        size_t n = 0;
        for (const NhSeqState& s : slots_) n += kv_cold_total(s.kv_k_cold, s.kv_v_cold);
        return n;
    }
    size_t allocated_bytes() const { return alloc_bytes_ + life_.total_held_bytes(); }
    int64_t router_nans() const { return nan_rows_; }
    bool nan_reported() const { return nan_reported_; }
    const OffloadStats* offload_stats() const { return offload_ ? &offload_->stats() : nullptr; }

private:
    size_t slot_bytes(int s) const;
    void invalidate_slot_graphs(int s);
    size_t alloc_slot_storage(int s);
    void free_slot_storage(int s);
    bool any_pending_pass() const;
    void tap_features(uint32_t l, int nb);
    void launch_norm_q8(const float* norm_w, int nb, cudaStream_t st);
    void encode_mamba(int slot_idx, uint32_t l, uint32_t m_idx, int nb);
    void encode_attn(int slot_idx, uint32_t l, uint32_t a_idx, int nb);
    void encode_moe_pre(uint32_t l, int nb, bool resident = false);
    void encode_lookahead(int moe_idx, int nb);
    struct PrePlan {
        bool fused = false, lat_in_kernel = false, fork_latent = false, sh_now = false;
    };
    PrePlan plan_moe_pre(const NhDevMoe& dm, const kern::MatvecArgs& rmv, const kern::MatvecArgs& lmv,
                         bool resident) const;
    void fork_moe_latent(uint32_t l, int nb);
    bool latent_fusable(const NhDevMoe& dm, const kern::MatvecArgs& lmv) const;
    void encode_moe_latent(uint32_t l, int nb, cudaStream_t st, bool matvec_done);
    void encode_moe_sh(uint32_t l, int nb, cudaStream_t st, cudaEvent_t after_up = nullptr);
    void fork_moe_sh(uint32_t l, int nb);
    void encode_moe_resident(uint32_t l, int nb);
    void encode_moe_offload_gpu(uint32_t l, int nb, int count, int first = 0);
    // The lookahead runs for the statistics (TONA_CUDA_LOOKAHEAD) or for the prefetch of the offload engine
    bool lookahead_on(int nb) const { return offload_ && (lookahead_ || offload_->lookahead_wanted(nb)); }
    bool lookahead_ = false;  // TONA_CUDA_LOOKAHEAD=1 or TONA_PREFETCH > 0: router lookahead (lookahead.h)
    bool split_hits_ = true;  // TONA_CUDA_SPLIT_HITS=0: all GPU experts after the promoted copies (the old order)
    void launch_moe_finish(uint32_t l, int nb, bool offloaded, bool has_cpu);
    void encode_pass_resident(int slot_idx, int nb, uint32_t l0, uint32_t l1);
    uint32_t part_end(int p) const;
    void run_pass_offload(int slot_idx, int nb);
    void run_slot(int slot_idx, const int32_t* tokens, int nb, float* host_logits, bool backup);
    void replay_recurrent(int slot_idx, int m);
    void exec_resident(int slot_idx, int nb);
    void exec_block_pre(int slot_idx, uint32_t l, int nb);
    void exec_moe_sh(int moe_idx, uint32_t l, int nb);
    void exec_moe_hit(int moe_idx, uint32_t l, int nb);
    void check_sync_timeout(cudaError_t err);
    void init_kv_pages();
    void quiesce_for_pages();

    DeviceInfo dev_;
    const NhWeights& w_;
    NemotronHparams h_;
    NhSeqLayout layout_;
    std::vector<uint32_t> mamba_idx_map_;
    std::vector<uint32_t> attn_idx_map_;
    int64_t max_ctx_ = 0;
    bool use_graphs_ = true;
    CudaStream stream_;
    // The shared expert of a resident MoE layer runs on this stream next to the router and the routed experts (they
    // share only read-only inputs): its three small kernels reach 200 to 300 GB/s alone (TONA_CUDA_SH_FORK=0 to turn
    // off)
    CudaStream side_stream_;
    CudaStream lat_stream_;
    CudaEvent ev_fork_, ev_sh_in_, ev_sh_done_, ev_lat_fork_, ev_lat_done_;
    bool lat_fork_ = true;  // TONA_CUDA_LAT_FORK=0 turns it off
    bool lat_forked_ = false;
    bool sh_late_ = true;  // TONA_CUDA_SH_LATE=0 turns it off
    bool sh_fork_ = true;
    // F32 router and top-k as one kernel, the last block runs the top-k (TONA_CUDA_ROUTER_FUSED: 0 off, 1 router +
    // top-k, 2 default, adds the latent-down matvec; one token only); counters, one per layer
    int router_fused_ = 0;
    DevBuf barrier_;
    NhScratch sc_;
    std::vector<NhSeqState> slots_;
    static constexpr int kGraphParts = 4;
    std::vector<CudaGraphExec> graphs_;  // resident: [seqs][BMAX][kGraphParts]
    std::vector<CudaGraphExec> graphs_blk_;
    std::vector<CudaGraphExec> graphs_sh_;
    std::vector<CudaGraphExec> graphs_hit_;
    std::unique_ptr<NhOffloadEngine> offload_;
    std::unique_ptr<KvPages> kv_pages_;  // the KV of the sequences on pages of the pool; null: allocations
    DevBuf pend_xbc_, pend_dt_;
    LayerWorkPlan work_plan_;
    PinnedBuf h_logits_, h_nan_;
    WatchdogTracker watchdog_;
    float* feat_ = nullptr;
    std::vector<int64_t> tap_layers_;
    int cur_slot_ = 0;
    backend::SlotLife life_;  // slots 1.. hold no storage until a conversation uses them
    size_t alloc_bytes_ = 0;
    int64_t nan_rows_ = 0;
    bool nan_reported_ = false;
};

}  // namespace tona::cuda
