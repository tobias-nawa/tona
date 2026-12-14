// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// NhOffloadEngine: the experts that the lookahead predicts for the next MoE block are copied ahead (placement only)
#include "backends/cuda/models/nemotron_h/nh_seq.h"
#include "backends/cuda/prefetch_filter.h"

namespace tona::cuda {

void NhOffloadEngine::prefetch_next(int moe_idx, int nb) {
    la_.receive(static_cast<uint32_t>(moe_idx), nb);
    const int next = moe_idx + 1;
    if (!prefetch_active() || next >= static_cast<int>(w_.moe_blocks().size())) return;
    const int* cand = la_.candidates(static_cast<uint32_t>(next), nb);
    if (cand == nullptr) return;
    const NhDevMoe& dm = w_.layers()[w_.moe_blocks()[next]].moe;
    const NhHostMoeExps& he = dm.host_exps;
    cudaStream_t cst = copy_stream_.get();
    const int issued = plan_prefetch_copies(
        {cand, nb, Lookahead::kK, pf_rank_, pf_max_}, caches_[next], pf_mask_, pf_seen_, [&](int e, int slot) {
            cuda_check(
                cudaMemcpyAsync(dm.up_exps.mut_ptr() + static_cast<int64_t>(slot) * he.up_eb,
                                he.up + static_cast<int64_t>(e) * he.up_eb, he.up_eb, cudaMemcpyHostToDevice, cst),
                "nh prefetch up");
            cuda_check(cudaMemcpyAsync(dm.down_exps.mut_ptr() + static_cast<int64_t>(slot) * he.down_eb,
                                       he.down + static_cast<int64_t>(e) * he.down_eb, he.down_eb,
                                       cudaMemcpyHostToDevice, cst),
                       "nh prefetch down");
        });
    if (issued == 0) return;
    stats_.prefetched += issued;
    stats_.upload_bytes += static_cast<double>(issued) * static_cast<double>(he.up_eb + he.down_eb);
    cuda_check(cudaEventRecord(ev_fill_done_[next], cst), "nh prefetch event");
}

}  // namespace tona::cuda
