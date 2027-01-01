// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Offload coordinator for Kolibri 1.1 MoE layers on CUDA: per-layer LRU cache, bit-exact CPU miss compute
// (tona::cpu::experts_ffn_fix), and asynchronous PCIe H2D slot refills on a dedicated copy stream.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/models/kolibri1/weights.h"
#include "backends/cuda/offload/offload.h"
#include "backends/cuda/plan.h"
#include "core/backend.h"
#include "cpu/experts/experts.h"

namespace tona::cuda::kolibri {

class KolibriOffload {
public:
    KolibriOffload(const KolibriWeights& w, const Kolibri1Hparams& h);
    ~KolibriOffload();
    KolibriOffload(const KolibriOffload&) = delete;
    KolibriOffload& operator=(const KolibriOffload&) = delete;

    void copy_route_d2h(const int* d_ids, const float* d_w, const int8_t* d_xq, const void* d_xm, int nb,
                        cudaStream_t compute_st);
    void plan_layer(uint32_t l, int nb, LayerWorkPlan& plan, cudaStream_t compute_st);
    void run_cpu_misses(uint32_t l, int nb, const LayerWorkPlan& plan);
    void copy_cpu_fix_h2d(int nb, const LayerWorkPlan& plan, cudaStream_t compute_st);
    void schedule_fills(uint32_t l, const LayerWorkPlan& plan, cudaStream_t compute_st);
    void sync_copies();
    // The copy stream has nothing queued: no copy reads a pinned expert (the tier may give a layer back)
    bool copies_idle() const { return cudaStreamQuery(copy_stream_.get()) == cudaSuccess; }
    void reset_caches();
    // The cached experts of layers [first, first + count) are dropped: their slots are lent (the MoE layers among them)
    void evict_layers(int first, int count);
    int lookup_slot(int moe_ord, int e) const { return caches_[moe_ord].lookup(e); }

    const int* d_tok_map() const { return d_work_.as<int>(); }
    const int* d_gpu_slots() const { return d_work_.as<int>() + work_cap_; }
    const int* d_gpu_xidx() const { return d_work_.as<int>() + 2 * work_cap_; }
    const int64_t* d_cpu_fix() const { return d_cpu_fix_.as<int64_t>(); }
    size_t allocated_bytes() const { return dev_bytes_; }
    const OffloadStats& stats() const { return stats_; }

private:
    const KolibriWeights& w_;
    Kolibri1Hparams h_;
    int fill_k_ = 2;
    size_t work_cap_ = 0;
    CudaStream copy_stream_;
    CudaEvent ev_route_;
    std::vector<CudaEvent> ev_moe_done_;
    std::vector<CudaEvent> ev_fill_done_;
    std::vector<LruCache> caches_;

    PinnedBuf h_ids_, h_w_, h_xq_, h_xm_;
    PinnedBuf h_work_, h_cpu_fix_;
    DevBuf d_work_, d_cpu_fix_;
    size_t dev_bytes_ = 0;

    std::vector<uint8_t> pinned_mask_;
    std::vector<cpu::ExpertW> cpu_ew_;
    cpu::ExpertScratch cpu_scratch_;
    OffloadStats stats_;
};

}  // namespace tona::cuda::kolibri
