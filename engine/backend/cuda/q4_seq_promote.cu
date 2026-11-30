// Q4OffloadEngine: misses copied over PCIe into victim slots and the startup calibration of the CPU share (the shared
// logic is in miss_promote.h).
#include <cstring>

#include "backend/cuda/miss_promote.h"
#include "backend/cuda/q4_seq.h"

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
        [&](int n, int nb) {
            LayerWorkPlan lp;
            for (int i = 0; i < n; ++i) lp.cpu_exps.push_back(i);
            lp.n_cpu_exps = n;
            lp.cpu_w.assign(static_cast<size_t>(n) * nb, 1.0f);
            run_cpu_misses(0, nb, lp);
        },
        cst);
    stats_.cpu_s = 0.0;
    log_share("qwen4exp", share_);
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

}  // namespace tona::cuda
