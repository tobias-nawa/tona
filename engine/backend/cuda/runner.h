// CUDA pass runner: resident single-graph decode (M1) and offloaded per-layer overlapped CPU-miss decode (M2).
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include "backend/backend.h"
#include "backend/cuda/device.h"
#include "backend/cuda/offload.h"
#include "backend/cuda/plan.h"
#include "backend/cuda/seq.h"
#include "backend/cuda/weights.h"
#include "model/qwen35moe.h"

namespace tona::cuda {

class Runner {
public:
    Runner(const DeviceInfo& dev, const Weights& w, const Qwen35MoeModel& m, int64_t max_ctx, int seqs);

    const float* forward(const int* slots, const int* n, int k, const int32_t* tok, bool backup);
    void commit(int m);
    void reset();
    void recover();

    void save_state();
    void load_state();
    void stash(backend::HostSnap& out) const;
    size_t stash_bytes() const;
    void unstash(const backend::HostSnap& in);
    bool snap_fits(const backend::HostSnap& in) const;

    int seqs() const { return static_cast<int>(slots_.size()); }
    int slot() const { return cur_slot_; }
    void use_slot(int s);
    const SeqState& cur() const { return slots_[cur_slot_]; }
    const SeqState& at(int s) const { return slots_[s]; }
    const SeqLayout& layout() const { return layout_; }
    size_t allocated_bytes() const { return alloc_bytes_; }
    int64_t router_nans() const { return nan_rows_; }
    bool nan_reported() const { return nan_reported_; }
    const OffloadStats* offload_stats() const { return offload_ ? &offload_->stats() : nullptr; }

private:
    void encode_deltanet(int slot_idx, uint32_t l, uint32_t dn_idx, int nb);
    void encode_attn(int slot_idx, uint32_t l, uint32_t attn_idx, int nb);
    void encode_layer_pre(int slot_idx, uint32_t l, int nb);
    void encode_layer_sh(uint32_t l, int nb);
    void encode_moe_resident(uint32_t l, int nb);
    void encode_moe_offload_gpu(uint32_t l, int nb, int n_gpu_work);
    void launch_moe_combine(uint32_t l, int nb, bool has_cpu);
    void encode_pass_resident(int slot_idx, int nb);
    void run_pass_offload(int slot_idx, int nb);
    void run_slot(int slot_idx, const int32_t* tokens, int nb, float* host_logits, bool backup);
    void exec_resident(int slot_idx, int nb);
    void exec_layer_pre(int slot_idx, uint32_t l, int nb);
    void exec_layer_sh(uint32_t l, int nb);
    void exec_layer_hit(uint32_t l, int nb);
    void check_sync_timeout(cudaError_t err);

    DeviceInfo dev_;
    const Weights& w_;
    Qwen35Hparams h_;
    SeqLayout layout_;
    std::vector<uint32_t> dn_idx_map_;
    std::vector<uint32_t> attn_idx_map_;
    int64_t max_ctx_ = 0;
    bool use_graphs_ = true;
    CudaStream stream_;
    Scratch sc_;
    std::vector<SeqState> slots_;
    std::vector<CudaGraphExec> graphs_;      // resident: [seqs * BMAX]
    std::vector<CudaGraphExec> graphs_pre_;  // offload: [seqs * BMAX * n_layer]
    std::vector<CudaGraphExec> graphs_sh_;   // offload shared expert: [BMAX * n_layer]
    std::vector<CudaGraphExec> graphs_hit_;  // offload all-hit MoE tail: [BMAX * n_layer]
    std::unique_ptr<OffloadEngine> offload_;
    LayerWorkPlan work_plan_;
    PinnedBuf h_logits_;
    PinnedBuf h_nan_;
    WatchdogTracker watchdog_;
    int cur_slot_ = 0;
    size_t alloc_bytes_ = 0;
    int64_t nan_rows_ = 0;
    bool nan_reported_ = false;
};

}  // namespace tona::cuda
