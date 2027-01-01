// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The expert part of an offloaded layer in the order "resident hits, then the promoted experts", shared by the three
// offload engines (Coder q4_seq.cu, Bolt nh_seq.cu, Ornith offload.cu): the hits run during the PCIe copies of the
// promoted experts instead of after them (research/measurements/2026-11-30-cuda-coder-offload-4090.md, +5 % decode).
#pragma once
#include <cuda_runtime.h>

#include "backends/cuda/device.h"
#include "backends/cuda/offload/offload.h"

namespace tona::cuda {

// In plan_layer, after the hit/miss loop and before promote_misses. The hits only need the fills of earlier passes:
// this wait is enqueued before promote_misses records the fill event anew, so the promoted experts' copies are waited
// for by wait_fill (the engine's wait_promoted) right before their own kernels.
inline void mark_hit_work(LayerWorkPlan& plan, cudaStream_t compute_st, cudaEvent_t fill_done) {
    plan.n_hit_work = plan.n_gpu_work;
    cuda_check(cudaStreamWaitEvent(compute_st, fill_done, 0), "wait fill");
}

inline void wait_fill(cudaStream_t compute_st, cudaEvent_t fill_done) {
    cuda_check(cudaStreamWaitEvent(compute_st, fill_done, 0), "wait promoted");
}

// The GPU experts of the layer in `plan`. launch(count, first) enqueues the experts of the work items
// [first, first + count) (every kernel works per item, so two ranges give the same bits as one launch); wait()
// makes the compute stream wait for the promoted copies; graph() runs the captured all-hit layer. Without the split
// (TONA_CUDA_SPLIT_HITS=0) every kernel comes after the copies, as before. Returns true when the graph ran the layer
// and nothing else is left to do for it.
template <class Launch, class Wait, class Graph>
bool run_gpu_experts(const LayerWorkPlan& plan, bool split_enabled, bool use_graphs, Launch&& launch, Wait&& wait,
                     Graph&& graph) {
    const int n_new = plan.n_gpu_work - plan.n_hit_work;
    const bool split = split_enabled && n_new > 0;
    if (n_new > 0 && !split) wait();
    if (plan.n_cpu_exps == 0 && use_graphs && !split) {
        graph();
        return true;
    }
    if (split) {
        launch(plan.n_hit_work, 0);
        wait();
        launch(n_new, plan.n_hit_work);
    } else {
        launch(plan.n_gpu_work, 0);
    }
    return false;
}

}  // namespace tona::cuda
