// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA pass runner for qwen4exp (Coder IQ1_M + external mtp-q8_0): resident & offloaded CUDA-Graph decode.
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/models/qwen4exp/q4_mtp.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "backends/cuda/models/qwen4exp/q4_seq.h"
#include "backends/cuda/models/qwen4exp/q4_weights.h"
#include "backends/cuda/plan.h"
#include "core/backend.h"
#include "core/memory/slot_life.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::cuda {

struct Q4RunnerLimits {
    int64_t max_ctx = 0;
    int seqs = 1;
    bool enable_mtp = false;
    int64_t kv_hot = INT64_MAX;  // cells of every QSA layer in VRAM, the rest in pinned RAM (kv_plan.h)
    bool kv_int8 = false;        // int8 rows (models/kv_int8.h) instead of F16 tensors
};

class Q4Runner {
public:
    Q4Runner(const DeviceInfo& dev, const Q4Weights& w, const Qwen4ExpModel& m, const Q4RunnerLimits& lim);

    // Pinned host memory of the cold KV cells of all sequences
    size_t kv_cold_bytes() const {
        size_t n = 0;
        for (const Q4SeqState& s : slots_) n += kv_cold_total(s.kv_k_cold, s.kv_v_cold);
        return n;
    }

    const float* forward(const int* slots, const int* n, int k, const int32_t* tok, bool backup);
    void commit(int m);
    void reset();
    void recover();

    void save_state();
    void load_state();
    void stash(backend::HostSnap& out) const;
    void stash_head(backend::HostSnap& out) const;
    std::vector<size_t> stash_plane_bytes() const;
    backend::SnapLayout snap_layout() const;
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const;
    size_t stash_bytes() const;
    backend::HeadStashShape head_shape() const { return mtp_ ? mtp_->stash_shape() : backend::HeadStashShape{}; }
    // Sizes of a snapshot with the head's part: a file is checked against them when it is read (checkpoint_file.cpp)
    size_t snap_state_bytes() const { return layout_.recurrent + head_shape().fixed(); }
    size_t snap_row_bytes() const { return layout_.kv_row() + head_shape().row(); }
    void unstash(const backend::HostSnap& in);
    bool snap_fits(const backend::HostSnap& in) const;

    bool has_mtp() const { return mtp_ != nullptr; }
    backend::MtpPick mtp_fill(int32_t next);
    backend::MtpPick mtp_step(int32_t tok);
    void mtp_step_multi(const int* slots, const int32_t* toks, int k, backend::MtpPick* out);
    void mtp_keep_logits(bool on);
    const float* mtp_logits() const;
    size_t mtp_rows() const { return mtp_ ? mtp_->rows() : 0; }
    int32_t mtp_token(size_t r) const { return mtp_ ? mtp_->token(r) : -1; }
    const MtpStats* mtp_stats() const { return mtp_ ? &mtp_->stats() : nullptr; }
    Q4MtpEngine* mtp_engine() { return mtp_.get(); }
    Q4OffloadEngine* offload_engine() { return offload_.get(); }
    cudaStream_t stream() const { return stream_.get(); }
    Q4SeqState& cur_mut() { return slots_[cur_slot_]; }
    void invalidate_pass_window(int slot);
    bool ensure_kv_capacity(int slot, int64_t needed_pos);  // true: reallocated (the graphs of the slot are reset)
    bool kv_reserve(int64_t positions);                     // between passes: false when the memory is not there
    bool kv_fits(int s, int64_t positions) const;           // read-only form of kv_reserve for the slot s

    int seqs() const { return static_cast<int>(slots_.size()); }
    int slot() const { return cur_slot_; }
    // use_slot allocates the storage of a slot that holds none yet; deactivate_slot gives it back (slot 0 stays)
    void use_slot(int s);
    bool slot_active(int s) const { return life_.active(s); }
    bool deactivate_slot(int s);
    const Q4SeqState& cur() const { return slots_[cur_slot_]; }
    const Q4SeqState& at(int s) const { return slots_[s]; }
    const Q4SeqLayout& layout() const { return layout_; }
    size_t allocated_bytes() const { return alloc_bytes_ + life_.total_held_bytes(); }
    int64_t router_nans() const { return nan_rows_; }
    bool nan_reported() const { return nan_reported_; }
    const OffloadStats* offload_stats() const { return offload_ ? &offload_->stats() : nullptr; }

private:
    std::vector<KvPlane> stash_planes(int64_t rows) const;  // the trunk's planes, then the head's
    void stash_head_part(backend::HostSnap& out) const;
    size_t slot_bytes(int s) const;
    void invalidate_slot_graphs(int s);
    size_t alloc_slot_storage(int s);
    void free_slot_storage(int s);
    bool any_pending_pass() const;
    static void ensure_quant_tables();
    void encode_gr(const DevGR& gr, float* inj_out, int nb);
    void encode_ple(int slot_idx, int nb);
    void encode_deltanet(int slot_idx, uint32_t l, uint32_t dn_idx, int nb);
    void encode_qsa_proj(int slot_idx, uint32_t l, uint32_t qsa_idx, int nb);
    void encode_qsa(int slot_idx, uint32_t l, uint32_t qsa_idx, int nb);
    void encode_layer_pre(int slot_idx, uint32_t l, int nb);
    void encode_layer_sh(uint32_t l, int nb);
    void encode_moe_resident(uint32_t l, int nb);
    // The lookahead runs for the statistics (TONA_CUDA_LOOKAHEAD) or for the prefetch of the offload engine
    bool lookahead_on(int nb) const { return offload_ && (lookahead_ || offload_->lookahead_wanted(nb)); }
    bool lookahead_ = false;  // TONA_CUDA_LOOKAHEAD=1 or TONA_PREFETCH > 0: router lookahead (lookahead.h)
    bool split_hits_ = true;  // TONA_CUDA_SPLIT_HITS=0: all GPU experts after the promoted copies (the old order)
    void encode_moe_offload_gpu(uint32_t l, int nb, int count, int first = 0);
    void encode_lookahead(uint32_t l, int nb);
    void launch_moe_combine(uint32_t l, int nb, bool has_cpu);
    void encode_pass_resident(int slot_idx, int nb);
    void run_pass_offload(int slot_idx, int nb);
    void run_slot(int slot_idx, const int32_t* tokens, int nb, float* host_logits, bool backup);
    void replay_recurrent(int slot_idx, int m);
    void exec_resident(int slot_idx, int nb);
    void exec_layer_pre(int slot_idx, uint32_t l, int nb);
    void exec_layer_sh(uint32_t l, int nb);
    void exec_layer_hit(uint32_t l, int nb);
    void check_sync_timeout(cudaError_t err);
    void init_kv_pages();
    void quiesce_for_pages();

    DeviceInfo dev_;
    const Q4Weights& w_;
    const Qwen4ExpModel& model_;
    Hparams h_;
    Q4SeqLayout layout_;
    std::vector<uint32_t> dn_idx_map_;
    std::vector<uint32_t> qsa_idx_map_;
    int64_t max_ctx_ = 0;
    bool use_graphs_ = true;
    CudaStream stream_;
    Q4Scratch sc_;
    std::vector<Q4SeqState> slots_;
    std::vector<CudaGraphExec> graphs_;
    std::vector<CudaGraphExec> graphs_pre_;
    std::vector<CudaGraphExec> graphs_sh_;
    std::vector<CudaGraphExec> graphs_hit_;
    std::vector<CudaGraphExec> graphs_replay_;
    std::unique_ptr<Q4OffloadEngine> offload_;
    std::unique_ptr<Q4MtpEngine> mtp_;
    std::unique_ptr<KvPages> kv_pages_;  // the KV of the sequences on pages of the pool; null: allocations
    DevBuf trunk_h_;                     // [seqs * BMAX, n_hc * d] f32
    // Pending recurrent inputs saved during nb > 1 passes for ~0.8 ms GPU-only partial commit rollback.
    DevBuf pend_ple_, pend_dn_qkv_, pend_dn_ba_, pend_idx_k_;
    std::vector<int64_t> fw_pos_;
    std::vector<int64_t> fw_nb_;
    LayerWorkPlan work_plan_;
    std::vector<int32_t> ple_rows_;
    PinnedBuf h_ple_, h_logits_, h_nan_;
    WatchdogTracker watchdog_;
    int cur_slot_ = 0;
    backend::SlotLife life_;  // slots 1.. hold no storage until a conversation uses them
    size_t alloc_bytes_ = 0;
    int64_t nan_rows_ = 0;
    bool nan_reported_ = false;
};

}  // namespace tona::cuda
