// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA M2 expert offload coordinator: per-layer LRU cache, overlapped CPU miss compute (tona::cpu::experts_ffn_fix),
// and asynchronous PCIe H2D slot refills on a dedicated non-blocking copy stream.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/diag/route_wait.h"
#include "backends/cuda/offload/lookahead.h"
#include "backends/cuda/offload/miss_promote.h"
#include "backends/cuda/offload/prefetch_gate.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/price_track.h"
#include "backends/cuda/weights.h"
#include "core/backend.h"
#include "cpu/experts/experts.h"
#include "models/qwen35moe/qwen35moe.h"

namespace tona::cuda {

struct OffloadStats {
    int64_t hits = 0;
    int64_t misses = 0;
    int64_t cpu_experts = 0;
    int64_t fills = 0;
    int64_t promoted = 0;    // misses copied over PCIe into a slot before their layer's kernel (nemotron_h_moe)
    int64_t prefetched = 0;  // experts copied ahead of their layer by the lookahead
    double upload_bytes = 0.0;
    double cpu_s = 0.0;
};

struct LayerWorkPlan {
    int n_gpu_work = 0;
    int n_hit_work = 0;  // the first n_hit_work items of the GPU list are resident hits; the rest waits for its copies
    int n_cpu_exps = 0;
    std::vector<int> cpu_exps;
    std::vector<float> cpu_w;  // [nb * n_cpu_exps]
    std::vector<int> fill_exps;
    std::vector<int> fill_slots;
};

class OffloadEngine {
public:
    OffloadEngine(const Weights& w, const Qwen35Hparams& h);
    ~OffloadEngine();
    OffloadEngine(const OffloadEngine&) = delete;
    OffloadEngine& operator=(const OffloadEngine&) = delete;

    // Copy routing output + quantized x from GPU to pinned host memory and record ev_route_.
    void copy_route_d2h(const int* d_exp_ids, const float* d_exp_w, const int8_t* d_xq, const void* d_xmeta, int nb,
                        cudaStream_t compute_st);
    Lookahead& lookahead() { return la_; }
    // The copy stream has nothing queued: no copy reads a pinned expert (the tier may give a layer back)
    // A page move changed the slots of layer l: its cache follows (vmm/kv_pages.h); between two passes only
    void resize_cache(uint32_t l, int slots) {
        if (slots < caches_[l].n_slots())
            caches_[l].shrink(slots);
        else
            caches_[l].grow(slots);
    }
    // Waits for the copies queued on the copy stream
    void sync_copies() const { cuda_check(cudaStreamSynchronize(copy_stream_.get()), "sync copies"); }
    bool copies_idle() const { return cudaStreamQuery(copy_stream_.get()) == cudaSuccess; }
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

    // Wait for route D2H, classify hits vs misses via LRU cache, upload GPU hit plan, and ensure prior refill done.
    void plan_layer(uint32_t l, int nb, LayerWorkPlan& plan, cudaStream_t compute_st);
    // The compute stream waits for the copies of the experts promoted by plan_layer (their kernels come after this)
    void wait_promoted(uint32_t l, cudaStream_t compute_st);

    // Execute missed experts on CPU (bit-exact AVX2/AVX-512) in parallel with GPU resident+shared experts.
    void run_cpu_misses(uint32_t l, int nb, const LayerWorkPlan& plan);

    // Copy CPU fixed-point output to GPU and schedule async LRU slot promotion after ev_moe_done[l].
    void finish_layer(uint32_t l, int nb, const LayerWorkPlan& plan, cudaStream_t compute_st);

    void sync_copies();
    void evict_tail_layers(int n_tail);
    void evict_layers(int first, int count);
    int lookup_slot(uint32_t l, int exp_id) const { return caches_[l].lookup(exp_id); }

    const int* d_tok_map() const { return d_work_.as<int>(); }
    const int* d_gpu_slots() const { return d_work_.as<int>() + work_cap_; }
    const int* d_gpu_xidx() const { return d_work_.as<int>() + 2 * work_cap_; }
    const int64_t* d_cpu_fix() const { return d_cpu_fix_.as<int64_t>(); }
    size_t allocated_bytes() const { return dev_bytes_; }
    const OffloadStats& stats() const { return stats_; }

private:
    // Misses beyond cpu_keep_ are copied into victim slots before the layer's kernel and computed by the GPU
    void promote_misses(uint32_t l, int nb, int nu, int keep, LayerWorkPlan& plan);
    void calibrate_share();
    // Copies the experts that the lookahead predicts for layer l + 1 into victim slots of its cache (copy stream)
    void prefetch_next(uint32_t l, int nb);

    const Weights& w_;
    Qwen35Hparams h_;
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
    std::vector<CudaEvent> ev_moe_done_;
    std::vector<CudaEvent> ev_fill_done_;
    std::vector<LruCache> caches_;

    PinnedBuf h_exp_ids_, h_exp_w_, h_xq_, h_xmeta_;
    PinnedBuf h_work_, h_cpu_fix_;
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
