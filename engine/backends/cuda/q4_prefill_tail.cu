// The expert phase of a layer whose host experts do not fit a ring buffer (the borrowed tail layers are entirely on the
// host), batch-major over the chunks of a sweep: one copy of an expert batch serves every chunk, where the on-demand
// staging copied the layer again for each chunk (research/measurements/2026-12-02-cuda-prefill-tail-layers.md)
#include <algorithm>

#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/q4_ops.h"
#include "backends/cuda/moe_tc_weights.h"
#include "backends/cuda/q4_prefill.h"
#include "base/env.h"

namespace tona::cuda {

// One staged batch for every chunk: the experts of the batch that the chunk routes tokens to
void Q4PrefillEngine::run_staged_tail(const DevMoe& moe, const HostLayerExps& he, const std::vector<int>& host_union,
                                      int n_chunks, cudaStream_t st) {
    cuda_check(cudaStreamWaitEvent(copy_stream_.get(), ev_free_[0], 0), "q4 pf wait free");
    enqueue_host_batch(he, host_union, 0, std::min<size_t>(q4_stage_batch(), host_union.size()), 0);
    for (size_t base = 0; base < host_union.size(); base += q4_stage_batch()) {
        const int cur = static_cast<int>((base / q4_stage_batch()) & 1);
        const size_t cnt = std::min<size_t>(q4_stage_batch(), host_union.size() - base);
        const size_t next_base = base + q4_stage_batch();
        if (next_base < host_union.size()) {
            cuda_check(cudaStreamWaitEvent(copy_stream_.get(), ev_free_[cur ^ 1], 0), "q4 pf wait free");
            enqueue_host_batch(he, host_union, next_base,
                               std::min<size_t>(q4_stage_batch(), host_union.size() - next_base), cur ^ 1);
        }
        cuda_check(cudaStreamWaitEvent(st, ev_stage_[cur], 0), "q4 pf wait stage");
        const uint8_t* raw = m_.stage_raw[cur];
        GxWeights gw{};
        const bool grouped =
            gx_from_tc(tc_weights_staged(moe, raw, stage_exp_stride_, stage_up_off_, stage_down_off_), gw);
        for (int c = 0; c < n_chunks; ++c) {
            bind_lane(c);
            buckets_.swap(tail_buckets_[static_cast<size_t>(cur_)]);
            std::vector<std::pair<int, int>> batch;
            for (size_t i = 0; i < cnt; ++i)
                if (!buckets_[host_union[base + i]].toks.empty())
                    batch.emplace_back(host_union[base + i], static_cast<int>(i));
            if (!batch.empty() && !(grouped && run_grouped(moe, gw, batch, st))) {
                for (const auto& [e, i] : batch) {
                    const uint8_t* ep = raw + static_cast<size_t>(i) * stage_exp_stride_;
                    run_one_expert(moe, {ep, ep + stage_up_off_, ep + stage_down_off_}, buckets_[e], st);
                }
            }
            buckets_.swap(tail_buckets_[static_cast<size_t>(cur_)]);
        }
        cuda_check(cudaEventRecord(ev_free_[cur], st), "q4 pf ev_free");
    }
}

// Layer l for all chunks of the sweep, after their attention halves and routing were queued
void Q4PrefillEngine::moe_tail(const Q4PrefillReq& req, uint32_t l, cudaStream_t st) {
    kern::upload_quant_tables();
    const DevMoe& moe = w_.layers()[l].moe;
    const int d = static_cast<int>(h_.d);
    const int n_chunks = sw_.n_chunks;
    if (tail_buckets_.size() < lane_.size()) tail_buckets_.resize(lane_.size(), std::vector<ExpBucket>(h_.n_expert));
    std::vector<std::vector<std::pair<int, int>>> vram(static_cast<size_t>(n_chunks));
    std::vector<char> used(h_.n_expert, 0);
    for (int c = 0; c < n_chunks; ++c) {
        bind_lane(c);
        cuda_check(cudaEventSynchronize(lane_[static_cast<size_t>(cur_)].routed), "q4 pf sync");
        const int nt = std::min(chunk_size_, sw_.span - c * chunk_size_);
        cuda_check(cudaMemsetAsync(m_.moe_acc, 0, static_cast<size_t>(nt) * d * sizeof(int64_t), st), "q4 pf zero");
        std::vector<int> host;
        buckets_.swap(tail_buckets_[static_cast<size_t>(cur_)]);
        build_buckets(l, nt, req.offload, vram[static_cast<size_t>(c)], host, st);
        buckets_.swap(tail_buckets_[static_cast<size_t>(cur_)]);
        for (int e : host) used[static_cast<size_t>(e)] = 1;
    }
    for (int c = 0; c < n_chunks; ++c) {  // experts that sit in VRAM slots, if the layer has any
        if (vram[static_cast<size_t>(c)].empty()) continue;
        bind_lane(c);
        buckets_.swap(tail_buckets_[static_cast<size_t>(cur_)]);
        GxWeights gw{};
        if (gx_from_tc(tc_weights_resident(moe), gw) && run_grouped(moe, gw, vram[static_cast<size_t>(c)], st)) {
            vram[static_cast<size_t>(c)].clear();
        }
        for (const auto& [e, slot] : vram[static_cast<size_t>(c)]) {
            const ExpPtrs ep{moe.gate_exps.ptr() + static_cast<int64_t>(slot) * moe.gate_exps.exp_bytes,
                             moe.up_exps.ptr() + static_cast<int64_t>(slot) * moe.up_exps.exp_bytes,
                             moe.down_exps.ptr() + static_cast<int64_t>(slot) * moe.down_exps.exp_bytes};
            run_one_expert(moe, ep, buckets_[e], st);
        }
        buckets_.swap(tail_buckets_[static_cast<size_t>(cur_)]);
    }
    std::vector<int> host_union;
    for (int e = 0; e < static_cast<int>(h_.n_expert); ++e)
        if (used[static_cast<size_t>(e)]) host_union.push_back(e);
    run_staged_tail(moe, w_.layers()[l].host_exps, host_union, n_chunks, st);
    for (int c = 0; c < n_chunks; ++c) {
        bind_lane(c);
        m_.R = m_.R0 + static_cast<size_t>(c) * sw_.r_stride;
        const int nt = std::min(chunk_size_, sw_.span - c * chunk_size_);
        moe_finish(moe, nt, st);
        if (env::integer("TONA_PF_DEBUG_HASH", 0)) debug_hash(l, c, nt, st);
    }
    if (ring_on_) ring_.release(step_, st);
}

}  // namespace tona::cuda
