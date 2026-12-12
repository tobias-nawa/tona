// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// NhOffloadEngine: the experts that the lookahead predicts for the next MoE block are copied ahead (placement only)
#include "backends/cuda/models/nemotron_h/nh_seq.h"

namespace tona::cuda {

void NhOffloadEngine::prefetch_next(int moe_idx, int nb) {
    la_.receive(static_cast<uint32_t>(moe_idx), nb);
    const int next = moe_idx + 1;
    if (!prefetch_active() || next >= static_cast<int>(w_.moe_blocks().size())) return;
    const int* cand = la_.candidates(static_cast<uint32_t>(next), nb);
    if (cand == nullptr) return;
    LruCache& nc = caches_[next];
    constexpr int kK = Lookahead::kK;
    // The wider top of the prediction is protected from eviction, the narrow top is what is copied
    std::fill(pf_mask_.begin(), pf_mask_.end(), 0);
    std::fill(pf_seen_.begin(), pf_seen_.end(), 0);
    for (int i = 0; i < nb * kK; ++i) pf_mask_[cand[i]] = 1;
    const NhDevMoe& dm = w_.layers()[w_.moe_blocks()[next]].moe;
    const NhHostMoeExps& he = dm.host_exps;
    cudaStream_t cst = copy_stream_.get();
    int issued = 0;
    bool full = false;
    for (int r = 0; r < pf_rank_ && issued < pf_max_ && !full; ++r) {
        for (int b = 0; b < nb && issued < pf_max_; ++b) {
            const int e = cand[b * kK + r];
            if (pf_seen_[e] || nc.lookup(e) >= 0) continue;
            pf_seen_[e] = 1;
            const int slot = nc.pick_victim(pf_mask_);
            if (slot < 0) {
                full = true;
                break;
            }
            cuda_check(
                cudaMemcpyAsync(dm.up_exps.mut_ptr() + static_cast<int64_t>(slot) * he.up_eb,
                                he.up + static_cast<int64_t>(e) * he.up_eb, he.up_eb, cudaMemcpyHostToDevice, cst),
                "nh prefetch up");
            cuda_check(cudaMemcpyAsync(dm.down_exps.mut_ptr() + static_cast<int64_t>(slot) * he.down_eb,
                                       he.down + static_cast<int64_t>(e) * he.down_eb, he.down_eb,
                                       cudaMemcpyHostToDevice, cst),
                       "nh prefetch down");
            nc.install(slot, e);
            ++issued;
        }
    }
    if (issued == 0) return;
    stats_.prefetched += issued;
    stats_.upload_bytes += static_cast<double>(issued) * static_cast<double>(he.up_eb + he.down_eb);
    cuda_check(cudaEventRecord(ev_fill_done_[next], cst), "nh prefetch event");
}

}  // namespace tona::cuda
