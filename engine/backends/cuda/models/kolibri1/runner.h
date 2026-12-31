// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA forward pass runner for Kolibri 1.1 (kolibri1): 40 sliding-window + 10 NVFP4 indexed sparse layers,
// 2 dense SwiGLU + 48 MoE (384 experts, top-6 Gate::SigmoidRaw, ungated shared expert), resident & offloaded.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kv/kv_pieces.h"
#include "backends/cuda/models/kolibri1/offload.h"
#include "backends/cuda/models/kolibri1/plan.h"
#include "backends/cuda/models/kolibri1/prefill.h"
#include "backends/cuda/models/kolibri1/state.h"
#include "backends/cuda/models/kolibri1/weights.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/split_pick.h"
#include "base/env.h"
#include "base/stall.h"
#include "core/backend.h"
#include "core/memory/slot_life.h"
#include "models/kolibri1/kolibri1.h"

namespace tona::cuda::kolibri {

inline int pick_kolibri_splits(const DeviceInfo& dev, const Kolibri1Hparams& h) {
    const int64_t ov = env::integer("TONA_CUDA_KOLIBRI_SPLITS", 0);
    if (ov > 0) return static_cast<int>(std::clamp<int64_t>(ov, 1, 64));
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev.device);
    return kolibri_attn_splits(sms, dev.bw_gbps, static_cast<int>(h.n_head), static_cast<int>(h.n_head_kv),
                               static_cast<int>(h.head_dim));
}

struct KolibriScratch {
    DevBuf step;      // kern::StepParams
    DevBuf inv_freq;  // [64] double precomputed RoPE inverse frequencies
    DevBuf r, xn, y;  // [BMAX, d]
    DevBuf xq, xm;    // [BMAX, d] int8, [BMAX, d/32] Q8Meta
    DevBuf t_q, t_k, t_v, t_o;
    DevBuf part_o, part_m, part_l;
    DevBuf qo_q, qo_m;
    DevBuf q_route;                   // [BMAX, kKolibriRouteMax, 72]
    DevBuf pool_mask;                 // [BMAX, max_blk]
    DevBuf scores;                    // [BMAX, max_ctx]
    DevBuf cells;                     // [BMAX, kKolibriMaxCells]
    DevBuf n_cells;                   // [BMAX]
    DevBuf dg, du, dact, dq_q, dq_m;  // dense FFN scratch
    DevBuf router_logits, exp_ids, exp_w, nan_rows;
    DevBuf eg, eu, eact, eq_q, eq_m, ed;
    DevBuf sh_g, sh_u, sh_act, sh_q, sh_m, sh_d;
    DevBuf logits;  // [BMAX, vocab]
};

class KolibriRunner {
public:
    KolibriRunner(const DeviceInfo& dev, const KolibriWeights& w, const Kolibri1Model& m, int64_t max_ctx, int seqs);
    ~KolibriRunner();
    KolibriRunner(const KolibriRunner&) = delete;
    KolibriRunner& operator=(const KolibriRunner&) = delete;

    const float* forward(const int* slots, const int* n, int k, const int32_t* tok);
    void prefill(const int32_t* tokens, int n, std::vector<float>* nll, const std::function<bool()>* stop) {
        if (n <= 0) return;
        if (!prefill_) throw std::logic_error("CUDA kolibri1: batched prefill unavailable");
        slots_[cur_slot_].pending.clear();
        ensure_kv_capacity(cur_slot_, slots_[cur_slot_].pos + n);
        if (offload_) offload_->sync_copies();
        prefill_->set_stop(stop);
        prefill_->prefill(slots_[cur_slot_], offload_.get(), tokens, n, nll, stream_.get());
    }
    int prefill_chunk() const { return prefill_ ? prefill_->chunk_size() : 0; }
    void commit(int m) {
        KolibriSeqState& st = slots_[cur_slot_];
        if (m < 0 || m > static_cast<int>(st.pending.size()))
            throw std::logic_error("CUDA kolibri1: commit out of range");
        st.tokens.insert(st.tokens.end(), st.pending.begin(), st.pending.begin() + m);
        st.pos += m;
        st.pending.clear();
    }
    void reset() {
        if (offload_) offload_->sync_copies();
        slots_[cur_slot_].reset(stream_.get());
        stream_.sync();
        try {
            if (slots_[cur_slot_].shrink_kv(h_, layout_)) graphs_[cur_slot_] = {};
        } catch (...) {
            graphs_[cur_slot_] = {};
            throw;
        }
    }
    bool ensure_kv_capacity(int slot, int64_t needed_pos);  // true: reallocated (the graphs of the slot are reset)
    bool kv_reserve(int64_t positions);                     // between passes: false when the memory is not there
    bool kv_fits(int s, int64_t positions) const;           // read-only form of kv_reserve for the slot s
    void recover() {
        (void)cudaGetLastError();
        if (offload_) offload_->reset_caches();
        for (auto& row : graphs_)
            for (auto& g : row) g.reset();
        cuda_check(cudaDeviceSynchronize(), "kolibri recover sync");
        // Only the failed request's slot: the server keeps other slots' sequences alive across a recover.
        slots_[cur_slot_].reset(stream_.get());
        stream_.sync();
    }

    void save_state() {
        slots_[cur_slot_].save_state(stream_.get());
        stream_.sync();
    }
    void load_state() {
        slots_[cur_slot_].load_state(stream_.get());
        stream_.sync();
    }
    void stash(backend::HostSnap& out) const { slots_[cur_slot_].stash(layout_, out, stream_.get()); }
    void stash_head(backend::HostSnap& out) const { slots_[cur_slot_].stash_head(out, stream_.get()); }
    std::vector<size_t> stash_plane_bytes() const { return kv_widths(layout_); }
    const uint8_t* stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const {
        kv_plane_read(slots_[cur_slot_].kv_planes(layout_).at(plane), row0, rows, scratch, stream_.get());
        return scratch;
    }
    size_t stash_bytes() const { return slots_[cur_slot_].stash_bytes(layout_); }
    void unstash(const backend::HostSnap& in) {
        if (snap_fits(in)) ensure_kv_capacity(cur_slot_, in.pos);
        slots_[cur_slot_].unstash(layout_, in, stream_.get());
        stream_.sync();
    }
    bool snap_fits(const backend::HostSnap& in) const { return slots_[cur_slot_].snap_fits(layout_, in); }

    int seqs() const { return static_cast<int>(slots_.size()); }
    int slot() const { return cur_slot_; }
    // use_slot allocates the storage of a slot that holds none yet; deactivate_slot gives it back (slot 0 stays)
    void use_slot(int s) {
        if (s < 0 || s >= static_cast<int>(slots_.size())) throw std::out_of_range("CUDA kolibri1: slot out of range");
        life_.ensure(s, [&](int k) { return alloc_slot_storage(k); });
        cur_slot_ = s;
    }
    bool slot_active(int s) const { return life_.active(s); }
    bool deactivate_slot(int s);
    const KolibriSeqState& cur() const { return slots_[cur_slot_]; }
    const KolibriSeqState& at(int s) const { return slots_[s]; }
    const KolibriSeqLayout& layout() const { return layout_; }
    size_t allocated_bytes() const { return alloc_bytes_ + life_.total_held_bytes(); }
    int64_t router_nans() const { return nan_rows_ + (prefill_ ? prefill_->router_nans() : 0); }
    bool nan_reported() const { return nan_reported_; }
    // Nothing is queued on the compute or the copy stream: no copy reads a pinned expert
    bool host_reads_idle() const {
        return cudaStreamQuery(stream_.get()) == cudaSuccess && (!offload_ || offload_->copies_idle());
    }
    void evict_layers(int first, int count) {
        if (offload_) offload_->evict_layers(first, count);
    }
    const OffloadStats* offload_stats() const { return offload_ ? &offload_->stats() : nullptr; }

private:
    size_t alloc_slot_storage(int s);
    void free_slot_storage(int s);
    bool any_pending_pass() const;
    size_t alloc_scratch();
    void run_slot(int slot_idx, const int32_t* tokens, int nb, float* host_logits);
    void run_slot_kernels(KolibriSeqState& st, int nb);
    void run_layer(KolibriSeqState& st, uint32_t l, int nb);
    void run_sliding(KolibriSeqState& st, const KolibriDevLayer& dl, uint32_t l, int nb);
    void run_sparse(KolibriSeqState& st, const KolibriDevLayer& dl, uint32_t l, int nb);
    void run_dense_ffn(const KolibriDevLayer& dl, int nb);
    void run_moe(const KolibriDevLayer& dl, uint32_t l, int nb);
    void run_shared_expert(const KolibriDevMoe& dm, int nb);
    void launch_dense_mv(const DevMat& mat, const float* xf, const int8_t* xq, const void* xm, float* y, int nb);
    void check_sync_timeout(cudaError_t err);

    DeviceInfo dev_;
    const KolibriWeights& w_;
    Kolibri1Hparams h_;
    KolibriSeqLayout layout_;
    int64_t max_ctx_ = 0;
    CudaStream stream_;
    KolibriScratch sc_;
    std::vector<KolibriSeqState> slots_;
    std::unique_ptr<KolibriOffload> offload_;
    std::unique_ptr<KolibriPrefillEngine> prefill_;
    LayerWorkPlan work_plan_;
    PinnedBuf h_logits_, h_nan_, h_step_;
    std::vector<std::array<CudaGraphExec, backend::BMAX + 1>> graphs_;
    WatchdogTracker watchdog_;
    bool use_graph_ = false;
    int attn_splits_ = 16;
    int cur_slot_ = 0;
    backend::SlotLife life_;  // slots 1.. hold no storage until a conversation uses them
    size_t alloc_bytes_ = 0;
    int64_t nan_rows_ = 0;
    bool nan_reported_ = false;
};

}  // namespace tona::cuda::kolibri
