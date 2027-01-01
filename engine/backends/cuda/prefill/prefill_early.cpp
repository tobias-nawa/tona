// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Early copy of the next layer's streamed experts (see prefill_early.h). The copy runs on its own stream and joins the
// compute stream through events; stream priority is not used because the CUDA guide says it applies mainly to kernel
// launches and may not be honored for memory transfers.
#include <algorithm>
#include <cstdio>
#include <utility>

#include "backends/cuda/prefill/prefill.h"

namespace tona::cuda {

void PrefillEngine::early_init(size_t pool_bytes) {
    early_ = EarlyBank{};
    if (w_.resident() || !borrowed_ || stage_exp_stride_ == 0) return;
    const size_t off = ((pool_bytes + 255) & ~size_t{255});
    const size_t arena = w_.borrow_arena_bytes();
    if (arena <= off) return;
    early_.stride = stage_exp_stride_;
    early_.cap = std::min<size_t>((arena - off) / (2 * early_.stride), h_.n_expert);
    if (early_.cap == 0) return;
    const size_t groups = (early_.cap + kEarlyGroup - 1) / kEarlyGroup;
    for (int p = 0; p < 2; ++p) {
        early_.base[p] = w_.borrow_arena() + off + p * early_.cap * early_.stride;
        early_.group_ev[p].assign(groups, nullptr);
        for (auto& ev : early_.group_ev[p]) {
            cuda_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "pf early ev");
        }
        cuda_check(cudaEventCreateWithFlags(&early_.free_ev[p], cudaEventDisableTiming), "pf early free");
        early_.slot_of[p].assign(h_.n_expert, -1);
    }
}

void PrefillEngine::early_destroy() {
    if (!early_.enabled()) return;
    (void)cudaStreamSynchronize(early_stream_.get());
    for (int p = 0; p < 2; ++p) {
        for (auto ev : early_.group_ev[p]) cudaEventDestroy(ev);
        if (early_.free_ev[p]) cudaEventDestroy(early_.free_ev[p]);
    }
}

// Start of a request: the offload cache of the layers the pool borrows is emptied, and with the early copy on, so is
// the cache of the layers the banks borrow; the copy of the first layer starts here
void PrefillEngine::early_begin(const PrefillReq& req) {
    early_on_ = false;
    if (!req.offload) return;
    if (!borrowed_) {
        req.offload->sync_copies();
        return;
    }
    early_offload_ = req.offload;
    visit_ = 0;
    early_.layer[0] = early_.layer[1] = -1;
    early_.copied = early_.used = 0;
    const int n_wide = std::min(req.n, chunk_size_);
    early_on_ = early_.enabled() &&
                early_copy_worth_it(static_cast<int>(h_.n_expert), static_cast<int>(h_.n_expert_used), n_wide);
    if (early_.enabled()) cuda_check(cudaStreamSynchronize(early_stream_.get()), "pf early sync");
    // The banks sit behind the pool: their layers hold no experts for the length of a pass that uses them
    const int n_evict = early_on_ ? w_.borrow_layers() : w_.borrow_pool_layers();
    req.offload->evict_layers(static_cast<int>(h_.n_layer) - w_.borrow_layers(), n_evict);
    if (early_on_) early_issue(0, n_wide, 0);
}

void PrefillEngine::early_issue(uint32_t l, int n_tok, int visit) {
    if (!early_on_ || !early_copy_worth_it(static_cast<int>(h_.n_expert), static_cast<int>(h_.n_expert_used), n_tok)) {
        return;
    }
    EarlyBank& b = early_;
    const int par = visit & 1;
    cudaStream_t cst = early_stream_.get();
    cuda_check(cudaStreamWaitEvent(cst, b.free_ev[par], 0), "pf early wait free");
    cuda_check(cudaStreamWaitEvent(cst, ev_pre_, 0), "pf early wait tasks");
    const HostLayerExps& he = w_.layers()[l].host_exps;
    std::fill(b.slot_of[par].begin(), b.slot_of[par].end(), -1);
    size_t n = 0;
    prof_.copy_begin(cst);
    for (int e = 0; e < static_cast<int>(h_.n_expert) && n < b.cap; ++e) {
        if (early_offload_->lookup_slot(l, e) >= 0) continue;
        uint8_t* dst = b.base[par] + n * b.stride;
        cuda_check(cudaMemcpyAsync(dst, he.gate + static_cast<int64_t>(e) * he.gate_eb, he.gate_eb,
                                   cudaMemcpyHostToDevice, cst),
                   "pf early gate");
        cuda_check(cudaMemcpyAsync(dst + stage_up_off_, he.up + static_cast<int64_t>(e) * he.up_eb, he.up_eb,
                                   cudaMemcpyHostToDevice, cst),
                   "pf early up");
        cuda_check(cudaMemcpyAsync(dst + stage_down_off_, he.down + static_cast<int64_t>(e) * he.down_eb, he.down_eb,
                                   cudaMemcpyHostToDevice, cst),
                   "pf early down");
        b.slot_of[par][e] = static_cast<int>(n++);
        if (n % kEarlyGroup == 0) cuda_check(cudaEventRecord(b.group_ev[par][n / kEarlyGroup - 1], cst), "pf early ev");
    }
    if (n % kEarlyGroup != 0) cuda_check(cudaEventRecord(b.group_ev[par][n / kEarlyGroup], cst), "pf early ev");
    prof_.copy_end(cst);
    b.layer[par] = static_cast<int>(l);
    b.copied += static_cast<long long>(n);
}

void PrefillEngine::early_next(uint32_t l, int n_tok, int n_after) {
    if (!early_on_) return;
    if (l + 1 < h_.n_layer) {
        early_issue(l + 1, n_tok, visit_ + 1);
    } else if (n_after > 0) {
        early_issue(0, n_after, visit_ + 1);
    }
}

void PrefillEngine::early_report() const {
    if (early_on_ && prof_.on()) {
        std::fprintf(stderr, "EARLY experts copied %lld, used %lld (%.1f%%), bank %zu experts\n", early_.copied,
                     early_.used, early_.copied > 0 ? 100.0 * early_.used / early_.copied : 0.0, early_.cap);
    }
}

void PrefillEngine::run_staged_batch(const DevMoe& moe, const uint8_t* raw,
                                     const std::vector<std::pair<int, int>>& batch, cudaStream_t st) {
    const TcWeights w = tc_weights_staged(moe, raw, stage_exp_stride_, stage_up_off_, stage_down_off_);
    // The same kernels as for resident experts: a token's result does not depend on which experts the cache holds
    if (moe_tc_eligible(moe, batch.size()) && run_experts_tc(w, batch, st)) return;
    if (run_grouped(w, batch, st)) return;
    for (const auto& [e, slot] : batch) {
        const uint8_t* ep = raw + static_cast<size_t>(slot) * stage_exp_stride_;
        run_one_expert(moe, {ep, ep + stage_up_off_, ep + stage_down_off_}, buckets_[e], st);
    }
}

// Takes the experts the early copy of this layer holds out of host_exps (hit: expert and bank slot)
void PrefillEngine::split_early(std::vector<int>& host_exps, std::vector<std::pair<int, int>>& hit) {
    const int par = visit_ & 1;
    if (!early_on_ || early_.layer[par] != static_cast<int>(cur_layer_)) return;
    std::vector<int> rest;
    for (const int e : host_exps) {
        const int slot = early_.slot_of[par][e];
        if (slot >= 0) {
            hit.emplace_back(e, slot);
        } else {
            rest.push_back(e);
        }
    }
    host_exps.swap(rest);
}

void PrefillEngine::run_early_experts(const DevMoe& moe, const std::vector<std::pair<int, int>>& hit, cudaStream_t st) {
    EarlyBank& b = early_;
    const int par = visit_ & 1;
    if (!early_on_ || b.layer[par] != static_cast<int>(cur_layer_)) return;
    for (size_t i = 0; i < hit.size(); i += kEarlyGroup) {
        const size_t cnt = std::min<size_t>(kEarlyGroup, hit.size() - i);
        const std::vector<std::pair<int, int>> batch(hit.begin() + i, hit.begin() + i + cnt);
        const int last = batch.back().second / kEarlyGroup;
        cuda_check(cudaStreamWaitEvent(st, b.group_ev[par][last], 0), "pf early wait");
        prof_.mark(st, "host_wait_h2d");
        run_staged_batch(moe, b.base[par], batch, st);
    }
    cuda_check(cudaEventRecord(b.free_ev[par], st), "pf early free rec");
    b.layer[par] = -1;
    b.used += static_cast<long long>(hit.size());
}

}  // namespace tona::cuda
