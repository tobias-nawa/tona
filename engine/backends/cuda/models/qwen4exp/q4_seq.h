// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-sequence GPU state, scratch buffers, PLE host lookup, and offload coordinator for qwen4exp on CUDA.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/diag/route_wait.h"
#include "backends/cuda/kv/kv_cold.h"
#include "backends/cuda/kv/kv_plane_widths.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "backends/cuda/models/qwen4exp/q4_weights.h"
#include "backends/cuda/offload/offload.h"
#include "backends/cuda/offload/prefetch_gate.h"
#include "backends/cuda/price_track.h"
#include "backends/cuda/vmm/kv_pages.h"
#include "core/backend_types.h"
#include "core/spec/mtp_stash.h"
#include "cpu/experts/experts.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::cuda {

struct Q4Recurrent {
    DevBuf blob;  // contiguous [dn_state..., dn_conv..., ple_hist, idx_raw...]
    std::vector<float*> dn_state;
    std::vector<float*> dn_conv;
    float* ple_hist = nullptr;
    std::vector<float*> idx_raw;
};

struct Q4SeqState {
    // Pages of the pool for the KV (vmm/kv_pages.h): ranges K0, V0, K1, V1 ... of this slot; null: DevBuf allocations
    KvPages* kv_pages = nullptr;
    std::vector<KvRange>* kv_ranges = nullptr;
    Q4Recurrent live;
    Q4Recurrent backup;
    Q4Recurrent saved;
    std::vector<DevBuf> kv_k;  // per QSA layer: [min(max_ctx, kv_hot), n_head_kv, head_dim] F16
    std::vector<DevBuf> kv_v;
    std::vector<PinnedBuf> kv_k_cold;  // the cells from kv_hot on, mapped pinned host memory (kv_plan.h)
    std::vector<PinnedBuf> kv_v_cold;
    int kv_row8 = 0;  // bytes of an int8 row of one layer (models/kv_int8.h), 0: F16 tensors; fixed by the layout
    int kv_row8_of(uint32_t) const { return kv_row8; }
    int64_t kv_hot = INT64_MAX;
    int64_t kv_cap = 0;  // positions the VRAM tensors hold; grows in steps up to max_ctx (core/memory/kv_dynamic.h)
    std::vector<DevBuf> idx_pool;  // per QSA layer: [max_blocks, idx_dim] F32
    int64_t pos = 0;
    std::vector<int32_t> tokens;
    bool has_saved = false;
    int64_t snap_pos = 0;
    std::vector<int32_t> snap_tokens;
    // M-RoPE (core/image_rows.h): RoPE position minus cache index of the next token, and the same at the snapshot. A
    // context with an image is not drafted by the MTP head (its virtual ids have no embedding row)
    int64_t rope_delta = 0, snap_rope_delta = 0;
    bool has_image = false, snap_has_image = false;
    void take_snapshot() {
        snap_pos = pos, snap_tokens = tokens, snap_rope_delta = rope_delta, snap_has_image = has_image;
    }
    void restore_snapshot() {
        pos = snap_pos, tokens = snap_tokens, rope_delta = snap_rope_delta, has_image = snap_has_image;
    }
    int pending_nb = 0;
    int32_t pending_tokens[backend::BMAX] = {};
};

struct Q4Scratch {
    DevBuf step, nan_rows;
    DevBuf emb, ple_emb, R, xn, hc_lo, hc_gate, mixed, inject, y;
    DevBuf xq, xmeta;
    DevBuf ple_key, ple_val, ple_gated, ple_normed;
    DevBuf qkv, conv, dn_q, dn_k, dn_v, dn_z, dn_beta, dn_alpha, dn_out;
    DevBuf qfull, q, gate, k, v, attn_out, part_o, part_ml;
    DevBuf idx_k_raw, idx_q, idx_scores, idx_cells, idx_ncells;
    DevBuf router, exp_ids, exp_w, exp_g, exp_u, exp_act, exp_aq, exp_am, exp_down;
    DevBuf sh_g, sh_u, sh_act, sh_xq, sh_xmeta, sh_down;
    DevBuf logits;
    int score_stride = 0;
    int max_cells = 0;
    size_t total_bytes = 0;
};

struct Q4ScratchCfg {
    int max_exp = 0;
    int max_used = 0;
    int64_t max_ctx = 0;
    size_t step_bytes = 0;
    size_t meta_bytes = 0;
};

Q4Scratch alloc_q4_scratch(const Hparams& h, const Q4ScratchCfg& cfg, cudaStream_t st);

Q4SeqState make_q4_seq(const Hparams& h, const Q4SeqLayout& l, int64_t max_ctx, cudaStream_t st,
                       KvPages* pages = nullptr, size_t slot = 0);
bool q4_kv_pages_make(Q4SeqState& s, const Q4SeqLayout& l, int64_t max_ctx, KvPages* pages, size_t slot);
bool q4_kv_pages_grow(Q4SeqState& s, const Q4SeqLayout& l, int64_t new_cap);
bool q4_kv_pages_shrink(Q4SeqState& s, const Q4SeqLayout& l, int64_t cap);
void release_q4_seq_kv(Q4SeqState& s);
void clear_q4_seq(Q4SeqState& s, cudaStream_t st);
// The KV tensors hold `needed_pos` positions: true when they were reallocated (graphs that hold their pointers are
// stale). On an allocation failure the capacity stays and the layers stay consistent.
bool ensure_q4_seq_kv(Q4SeqState& s, const Q4SeqLayout& l, int64_t needed_pos, int64_t max_ctx, cudaStream_t st);
bool shrink_q4_seq_kv(Q4SeqState& s, const Q4SeqLayout& l, int64_t max_ctx);  // back to the first step
void copy_q4_recurrent(const Q4Recurrent& from, Q4Recurrent& to, cudaStream_t st);
std::vector<KvPlane> q4_kv_planes(const Q4SeqState& s, const Q4SeqLayout& l);
void stash_q4_seq_head(const Q4SeqState& s, const Hparams& h, const Q4SeqLayout& l, backend::HostSnap& out,
                       cudaStream_t st);
void stash_q4_seq(const Q4SeqState& s, const Hparams& h, const Q4SeqLayout& l, backend::HostSnap& out, cudaStream_t st);
// Restores the trunk; the part of the MTP head (core/spec/mtp_stash.h) is the caller's
void unstash_q4_seq(Q4SeqState& s, const Hparams& h, const Q4SeqLayout& l, const backend::HostSnap& in,
                    const backend::SnapLimits& lim, cudaStream_t st);
bool snap_fits_q4_seq(const Hparams& h, const Q4SeqLayout& l, const backend::HostSnap& in,
                      const backend::SnapLimits& lim);

// Host-side PLE lookup: computes [n, d] f32 PLE embeddings for tokens[0..n) following prefix[0..prefix_len).
void fill_ple_host(const Qwen4ExpModel& m, const std::vector<int32_t>& prefix, const int32_t* tokens, int n,
                   float* out);

class Q4OffloadEngine {
public:
    // The copy stream has nothing queued: no copy reads a pinned expert (the tier may give a layer back)
    bool copies_idle() const { return cudaStreamQuery(copy_stream_.get()) == cudaSuccess; }

    Q4OffloadEngine(const Q4Weights& w, const Hparams& h);
    ~Q4OffloadEngine();
    Q4OffloadEngine(const Q4OffloadEngine&) = delete;
    Q4OffloadEngine& operator=(const Q4OffloadEngine&) = delete;

    void copy_route_d2h(const int* d_exp_ids, const float* d_exp_w, const int8_t* d_xq, const void* d_xmeta, int nb,
                        cudaStream_t compute_st);
    void plan_layer(uint32_t l, int nb, LayerWorkPlan& plan, cudaStream_t compute_st);
    // The compute stream waits for the copies of the experts promoted by plan_layer (their kernels come after this)
    void wait_promoted(uint32_t l, cudaStream_t compute_st);
    void run_cpu_misses(uint32_t l, int nb, const LayerWorkPlan& plan);
    void finish_layer(uint32_t l, int nb, const LayerWorkPlan& plan, cudaStream_t compute_st);
    // A page move changed the slots of layer l: its cache follows (vmm/kv_pages.h); between two passes only
    void resize_cache(uint32_t l, int slots) {
        if (slots < caches_[l].n_slots())
            caches_[l].shrink(slots);
        else
            caches_[l].grow(slots);
    }
    void sync_copies();
    void evict_tail_layers(int n_tail);
    // Drops the cache of `count` layers from `first` (the layers whose slots a loan takes)
    void evict_layers(int first, int count);
    int lookup_slot(uint32_t l, int exp_id) const { return caches_[l].lookup(exp_id); }

    const int* d_tok_map() const { return d_work_.as<int>(); }
    const int* d_gpu_slots() const { return d_work_.as<int>() + work_cap_; }
    const int* d_gpu_xidx() const { return d_work_.as<int>() + 2 * work_cap_; }
    const int64_t* d_cpu_fix() const { return d_cpu_fix_.as<int64_t>(); }
    size_t allocated_bytes() const { return dev_bytes_; }
    const OffloadStats& stats() const { return stats_; }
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
    // Before copy_route_d2h: the candidates of the next layer were computed for this one

private:
    // Misses beyond cpu_keep_ are copied into victim slots before the layer's kernel and computed by the GPU
    void promote_misses(uint32_t l, int nb, int nu, int keep, LayerWorkPlan& plan);
    void fetch_cpu_inputs(int nb, cudaStream_t compute_st);
    // Copies the experts that the lookahead predicts for layer l + 1 into victim slots of its cache (copy stream)
    void prefetch_next(uint32_t l, int nb);
    void calibrate_share();

    const Q4Weights& w_;
    Hparams h_;
    int fill_k_ = 2;
    int cpu_keep_ = -1;  // TONA_CUDA_CPU_KEEP: -1 no promotion, k misses left to the CPU, kKeepAuto the share_ model
    ShareModel share_;
    Lookahead la_;
    RouteWait route_wait_;  // TONA_ROUTE_WAIT=1 (route_wait.h)
    PriceTracker price_;    // the measured load of the CPU as a scale on its calibrated prices (price_track.h)
    PrefetchGate pf_gate_;  // the prefetch pauses while a copy costs more than a third of a layer (prefetch_gate.h)
    int pf_max_ = 0;        // TONA_PREFETCH: experts copied ahead per layer (0: off)
    int pf_rank_ = 8;       // TONA_PREFETCH_RANK: candidates per token that are looked at
    std::vector<uint8_t> pf_mask_, pf_seen_;
    size_t work_cap_ = 0;
    CudaStream copy_stream_;
    CudaEvent ev_route_;
    const float* d_route_w_ = nullptr;
    const int8_t* d_route_xq_ = nullptr;
    const void* d_route_xmeta_ = nullptr;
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
