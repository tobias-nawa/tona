// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sequence state (Mamba-2 SSM/conv + plain F16 KV), decode scratch, and uneven-MoE offload engine for nemotron_h_moe.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/diag/route_wait.h"
#include "backends/cuda/kv/kv_cold.h"
#include "backends/cuda/kv/kv_plane_widths.h"
#include "backends/cuda/models/nemotron_h/nh_plan.h"
#include "backends/cuda/models/nemotron_h/nh_weights.h"
#include "backends/cuda/offload/lookahead.h"
#include "backends/cuda/offload/miss_promote.h"
#include "backends/cuda/offload/offload.h"
#include "backends/cuda/offload/prefetch_gate.h"
#include "backends/cuda/price_track.h"
#include "backends/cuda/vmm/kv_pages.h"
#include "core/backend_types.h"
#include "cpu/experts/experts.h"

namespace tona::cuda {

struct NhRecurrentViews {
    DevBuf blob;
    std::vector<float*> ssm;
    std::vector<float*> conv;
};

struct NhSeqState {
    // Pages of the pool for the KV (vmm/kv_pages.h): ranges K0, V0, K1, V1 ... of this slot; null: DevBuf allocations
    KvPages* kv_pages = nullptr;
    std::vector<KvRange>* kv_ranges = nullptr;
    NhRecurrentViews live;
    NhRecurrentViews backup;
    NhRecurrentViews saved;
    std::vector<DevBuf> kv_k;  // the cells [0, min(max_ctx, kv_hot)) of each attention layer
    std::vector<DevBuf> kv_v;
    std::vector<PinnedBuf> kv_k_cold;  // the cells from kv_hot on, mapped pinned host memory (kv_plan.h)
    std::vector<PinnedBuf> kv_v_cold;
    std::vector<int> kv_row8;  // per attention layer: bytes of an int8 row (models/kv_int8.h), 0: F16 tensors
    int kv_row8_of(uint32_t i) const { return i < kv_row8.size() ? kv_row8[i] : 0; }
    int64_t kv_hot = INT64_MAX;
    int64_t kv_cap = 0;  // positions the VRAM tensors hold; grows in steps up to max_ctx (core/memory/kv_dynamic.h)
    int64_t pos = 0;
    int64_t snap_pos = 0;
    bool has_saved = false;
    int pending_nb = 0;
    int32_t pending_tokens[backend::BMAX] = {};
    std::vector<int32_t> tokens;
    std::vector<int32_t> snap_tokens;
};

struct NhScratch {
    DevBuf step, R, xn, y, xq, xmeta;
    DevBuf zxbcdt, conv_out, ssm_y;
    DevBuf q, k, v, attn_out, part_o, part_ml;
    DevBuf router, xl, xl_xq, xl_xmeta, exp_u, exp_act, exp_down, y_lat, y_lat_xq, y_lat_xmeta, y_up;
    DevBuf sh_u, sh_act, sh_xq, sh_xmeta, sh_down;
    DevBuf exp_ids, exp_w, nan_rows, logits;
    size_t total_bytes = 0;
};

struct NhScratchSizes {
    int max_exp = 0;
    int max_used = 0;
    int max_eff = 0;
    int max_nkv = 0;
    size_t step_bytes = 0;
    size_t meta_bytes = 0;
};

NhSeqState make_nh_seq(const NemotronHparams& h, const NhSeqLayout& layout, int64_t max_ctx, cudaStream_t st,
                       KvPages* pages = nullptr, size_t slot = 0);
bool nh_kv_pages_make(NhSeqState& s, const NhSeqLayout& l, int64_t max_ctx, KvPages* pages, size_t slot);
bool nh_kv_pages_grow(NhSeqState& s, const NhSeqLayout& l, int64_t new_cap);
bool nh_kv_pages_shrink(NhSeqState& s, const NhSeqLayout& l, int64_t cap);
void release_nh_seq_kv(NhSeqState& s);
void copy_nh_recurrent(const NhRecurrentViews& src, NhRecurrentViews& dst, cudaStream_t st);
void clear_nh_seq(NhSeqState& s, cudaStream_t st);
bool nh_kv_steps(const NhSeqLayout& l);  // the KV can grow in steps (every attention layer has the same cell size)
// The KV tensors hold `needed_pos` positions: true when they were reallocated (graphs that hold their pointers are
// stale). On an allocation failure the capacity stays and the layers stay consistent.
bool ensure_nh_seq_kv(NhSeqState& s, const NhSeqLayout& l, int64_t needed_pos, int64_t max_ctx, cudaStream_t st);
bool shrink_nh_seq_kv(NhSeqState& s, const NhSeqLayout& l, int64_t max_ctx);  // back to the first step
std::vector<KvPlane> nh_kv_planes(const NhSeqState& s, const NhSeqLayout& layout);
void stash_nh_seq_head(const NhSeqState& s, const NemotronHparams& h, const NhSeqLayout& layout, backend::HostSnap& out,
                       cudaStream_t st);
void stash_nh_seq(const NhSeqState& s, const NemotronHparams& h, const NhSeqLayout& layout, backend::HostSnap& out,
                  cudaStream_t st);
void unstash_nh_seq(NhSeqState& s, const NemotronHparams& h, const NhSeqLayout& layout, const backend::HostSnap& in,
                    int64_t max_ctx, cudaStream_t st);
bool snap_fits_nh_seq(const NemotronHparams& h, const NhSeqLayout& layout, const backend::HostSnap& in,
                      int64_t max_ctx);
NhScratch alloc_nh_scratch(const NemotronHparams& h, const NhScratchSizes& sz, cudaStream_t st);

struct NhRouteCopy {
    const int* exp_ids = nullptr;
    const float* exp_w = nullptr;
    const int8_t* xq = nullptr;
    const void* xmeta = nullptr;
};

class NhOffloadEngine {
public:
    // The copy stream has nothing queued: no copy reads a pinned expert (the tier may give a layer back)
    bool copies_idle() const { return cudaStreamQuery(copy_stream_.get()) == cudaSuccess; }

    NhOffloadEngine(const NhWeights& w, const NemotronHparams& h);
    ~NhOffloadEngine();

    void copy_route_d2h(int moe_idx, const NhRouteCopy& rc, int nb, cudaStream_t compute_st, bool lookahead = false);
    Lookahead& lookahead() { return la_; }
    cudaEvent_t route_event() const { return ev_route_; }
    // The calibrated prices at the load of the CPU measured while running
    // The calibrated prices of the wait mode of the pool, hot ones where the layers are shorter than the team parks
    ShareModel base_share() const { return share_.at(pool_spinning(), 1000.0 * pf_gate_.recent_layer_ms()); }
    ShareModel live_share() const { return base_share().scaled(price_.scale()); }
    // Whether the lookahead runs for the next layer of a pass of nb tokens: for the statistics, or while the prefetch
    // is on and the rule (prefetch_gate.h) does not pause it
    bool lookahead_wanted(int nb) const {
        return la_.stats_on() ||
               (prefetch_active() && pf_gate_.allow(share_.pcie_per, live_share().cpu_one(nb), nb, cpu_keep_));
    }

    // Prefetch is for the promotion path: with every miss on the CPU (a cheap CPU call) the copies would only compete
    bool prefetch_active() const { return pf_max_ > 0 && !(cpu_keep_ == kKeepAuto && live_share().cheap_cpu_call()); }
    void plan_layer(int moe_idx, int nb, LayerWorkPlan& plan, cudaStream_t compute_st);
    // The compute stream waits for the copies of the experts promoted by plan_layer (their kernels come after this)
    void wait_promoted(int moe_idx, cudaStream_t compute_st);
    void run_cpu_misses(int moe_idx, int nb, const LayerWorkPlan& plan);
    void finish_layer(int moe_idx, int nb, const LayerWorkPlan& plan, cudaStream_t compute_st);
    // A page move changed the slots of MoE layer moe_idx: its cache follows (vmm/kv_pages.h); between two passes only
    void resize_cache(int moe_idx, int slots) {
        if (slots < caches_[moe_idx].n_slots())
            caches_[moe_idx].shrink(slots);
        else
            caches_[moe_idx].grow(slots);
    }
    void sync_copies();
    void evict_tail_layers(int n_tail);
    // Drops the cache of `count` layers from `first` (the layers whose slots a loan takes)
    void evict_layers(int first, int count);
    int lookup_slot(int moe_idx, int expert) const { return caches_[moe_idx].lookup(expert); }

    const int* d_tok_map() const { return d_work_.as<int>(); }
    const int* d_gpu_slots() const { return d_work_.as<int>() + work_cap_; }
    const int* d_gpu_xidx() const { return d_work_.as<int>() + 2 * work_cap_; }
    const int64_t* d_cpu_fix() const { return d_cpu_fix_.as<int64_t>(); }
    const OffloadStats& stats() const { return stats_; }
    size_t allocated_bytes() const { return dev_bytes_; }

private:
    // Misses beyond cpu_keep_ are copied into victim slots before this layer's expert kernel and computed by the GPU:
    // their work moves from the CPU list to the GPU list
    void promote_misses(int moe_idx, int nb, int nu, int keep, LayerWorkPlan& plan);
    void calibrate_share();
    // Copies the experts that the lookahead predicts for the next MoE block into victim slots of its cache
    void prefetch_next(int moe_idx, int nb);

    const NhWeights& w_;
    NemotronHparams h_;
    size_t lat_ = 0;
    int fill_k_ = 2;
    int cpu_keep_ = -1;  // TONA_CUDA_CPU_KEEP: -1 no promotion, k misses left to the CPU, kKeepAuto the share_ model
    ShareModel share_;
    Lookahead la_;
    RouteWait route_wait_;  // TONA_ROUTE_WAIT=1 (route_wait.h)
    PriceTracker price_;    // the measured load of the CPU as a scale on its calibrated prices (price_track.h)
    PrefetchGate pf_gate_;  // the prefetch pauses while a copy costs more than a third of a layer (prefetch_gate.h)
    int pf_max_ = 0;        // TONA_PREFETCH: experts copied ahead per block (0: off)
    int pf_rank_ = 8;       // TONA_PREFETCH_RANK: candidates per token that are looked at
    std::vector<uint8_t> pf_mask_, pf_seen_;
    size_t work_cap_ = 0;
    CudaStream copy_stream_;
    CudaEvent ev_route_;
    std::vector<CudaEvent> ev_moe_done_;
    std::vector<CudaEvent> ev_fill_done_;
    std::vector<LruCache> caches_;

    PinnedBuf h_exp_ids_, h_exp_w_, h_xq_, h_xmeta_, h_work_, h_cpu_fix_;
    DevBuf d_work_, d_cpu_fix_;
    size_t dev_bytes_ = 0;
    std::vector<uint8_t> pinned_mask_;
    std::vector<int> miss_pos_;
    MissPromoter promoter_;
    std::vector<cpu::ExpertW> cpu_ew_;
    cpu::ExpertScratch cpu_scratch_;
    OffloadStats stats_;
};

}  // namespace tona::cuda
