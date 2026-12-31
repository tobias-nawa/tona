// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Q4OffloadEngine: misses copied over PCIe into victim slots and the startup calibration of the CPU share (the shared
// logic is in miss_promote.h).
#include <cstring>

#include "backends/cuda/models/qwen4exp/q4_seq.h"
#include "backends/cuda/offload/miss_promote.h"
#include "backends/cuda/offload/prefetch_filter.h"

namespace tona::cuda {

void Q4OffloadEngine::calibrate_share() {
    const HostLayerExps& he = w_.layers()[0].host_exps;
    DevBuf scratch(static_cast<size_t>(he.gate_eb + he.up_eb + he.down_eb));
    cudaStream_t cst = copy_stream_.get();
    std::memset(h_xq_.as<int8_t>(), 0, h_xq_.bytes());
    std::memset(h_xmeta_.as<cpu::Q8Meta>(), 0, h_xmeta_.bytes());
    share_ = measure_share(
        [&](int i) {
            const int64_t e = i % static_cast<int64_t>(h_.n_expert);
            uint8_t* d = scratch.as<uint8_t>();
            cuda_check(cudaMemcpyAsync(d, he.gate + e * he.gate_eb, he.gate_eb, cudaMemcpyHostToDevice, cst),
                       "calibrate gate");
            cuda_check(cudaMemcpyAsync(d + he.gate_eb, he.up + e * he.up_eb, he.up_eb, cudaMemcpyHostToDevice, cst),
                       "calibrate up");
            cuda_check(cudaMemcpyAsync(d + he.gate_eb + he.up_eb, he.down + e * he.down_eb, he.down_eb,
                                       cudaMemcpyHostToDevice, cst),
                       "calibrate down");
        },
        [&](int n, int nb, int t) {
            LayerWorkPlan lp;
            fill_calibration_experts(lp.cpu_exps, n, h_.n_expert);
            lp.n_cpu_exps = static_cast<int>(lp.cpu_exps.size());
            calibration_weights(lp, lp.n_cpu_exps, nb, t);
            run_cpu_misses(0, nb, lp);
        },
        cst);
    stats_.cpu_s = 0.0;
    log_share("qwen4exp", share_);
}

void Q4OffloadEngine::prefetch_next(uint32_t l, int nb) {
    la_.receive(l, nb);
    if (!prefetch_active() || l + 1 >= h_.n_layer) return;
    const int* cand = la_.candidates(l + 1, nb);
    if (cand == nullptr) return;
    const DevMoe& dm = w_.layers()[l + 1].moe;
    const HostLayerExps& he = w_.layers()[l + 1].host_exps;
    const int issued =
        plan_prefetch_copies({cand, nb, Lookahead::kK, pf_rank_, pf_max_}, caches_[l + 1], pf_mask_, pf_seen_,
                             [&](int e, int slot) { copy_expert_gud(dm, he, e, slot, copy_stream_.get()); });
    if (issued == 0) return;
    stats_.prefetched += issued;
    stats_.upload_bytes += static_cast<double>(issued) * static_cast<double>(he.gate_eb + he.up_eb + he.down_eb);
    cuda_check(cudaEventRecord(ev_fill_done_[l + 1], copy_stream_.get()), "q4 prefetch event");
}

void Q4OffloadEngine::promote_misses(uint32_t l, int nb, int nu, int keep, LayerWorkPlan& plan) {
    const DevMoe& dm = w_.layers()[l].moe;
    const HostLayerExps& he = w_.layers()[l].host_exps;
    cudaStream_t cst = copy_stream_.get();
    int* tmap = h_work_.as<int>();
    const PromoteView view{caches_[l],           pinned_mask_, miss_pos_, h_exp_ids_.as<int>(), tmap, tmap + work_cap_,
                           tmap + 2 * work_cap_, nb,           nu};
    const int moved = promoter_.run(view, keep, plan, [&](int e, int slot) { copy_expert_gud(dm, he, e, slot, cst); });
    stats_.promoted += moved;
    stats_.upload_bytes += static_cast<double>(moved) * static_cast<double>(he.gate_eb + he.up_eb + he.down_eb);
    if (moved > 0) cuda_check(cudaEventRecord(ev_fill_done_[l], cst), "promote event");
}

void Q4OffloadEngine::fetch_cpu_inputs(int nb, cudaStream_t compute_st) {
    const size_t n_ew = static_cast<size_t>(nb) * h_.n_expert_used;
    cuda_check(
        cudaMemcpyAsync(h_exp_w_.as<float>(), d_route_w_, n_ew * sizeof(float), cudaMemcpyDeviceToHost, compute_st),
        "q4 d2h w");
    cuda_check(cudaMemcpyAsync(h_xq_.as<int8_t>(), d_route_xq_, static_cast<size_t>(nb) * h_.d, cudaMemcpyDeviceToHost,
                               compute_st),
               "q4 d2h xq");
    cuda_check(cudaMemcpyAsync(h_xmeta_.as<cpu::Q8Meta>(), d_route_xmeta_,
                               static_cast<size_t>(nb) * (h_.d / 32) * sizeof(cpu::Q8Meta), cudaMemcpyDeviceToHost,
                               compute_st),
               "q4 d2h xmeta");
    cuda_check(cudaStreamSynchronize(compute_st), "q4 sync cpu inp");
}

}  // namespace tona::cuda
