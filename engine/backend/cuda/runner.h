// CUDA pass runner: scratch allocation, per-(slot, nb) CUDA Graph capture/launch, commit rollback, and state I/O.
#pragma once
#include <cstdint>
#include <vector>

#include "backend/backend.h"
#include "backend/cuda/device.h"
#include "backend/cuda/plan.h"
#include "backend/cuda/seq.h"
#include "backend/cuda/weights.h"
#include "model/qwen35moe.h"

namespace tona::cuda {

struct Scratch {
    DevBuf step, nan_rows;
    DevBuf r, xnorm, y, xq, xmeta;
    DevBuf qkv, conv, dn_q, dn_k, dn_v, dn_z, dn_beta, dn_alpha, dn_out;
    DevBuf qfull, q, gate, k, v, attn_out, part_o, part_ml;
    DevBuf router, exp_ids, exp_w, exp_g, exp_u, exp_act, exp_down;
    DevBuf sh_g, sh_u, sh_act, sh_down;
    DevBuf logits;
    size_t total_bytes = 0;
};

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

private:
    void init_scratch();
    void encode_deltanet(int slot_idx, uint32_t l, uint32_t dn_idx, int nb);
    void encode_attn(int slot_idx, uint32_t l, uint32_t attn_idx, int nb);
    void encode_moe(uint32_t l, int nb);
    void encode_pass(int slot_idx, int nb);
    void run_slot(int slot_idx, const int32_t* tokens, int nb, float* host_logits, bool backup);
    void exec_graph_or_stream(int slot_idx, int nb);

    DeviceInfo dev_;
    const Weights& w_;
    Qwen35Hparams h_;
    SeqLayout layout_;
    int64_t max_ctx_ = 0;
    bool use_graphs_ = true;
    CudaStream stream_;
    Scratch sc_;
    std::vector<SeqState> slots_;
    std::vector<CudaGraphExec> graphs_;  // [seqs * BMAX], indexed by slot * BMAX + (nb - 1)
    PinnedBuf h_logits_;
    PinnedBuf h_nan_;
    int cur_slot_ = 0;
    size_t alloc_bytes_ = 0;
    int64_t nan_rows_ = 0;
    bool nan_reported_ = false;
};

}  // namespace tona::cuda
