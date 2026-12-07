// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The expert phase of a layer whose host experts do not fit a ring buffer (the borrowed tail layers or tight-VRAM
// offload without a ring), batch-major over the chunks of a sweep: one copy of an expert batch serves every chunk,
// where on-demand staging copied the layer again for each chunk
// (research/measurements/2026-12-02-cuda-prefill-tail-layers.md)
#include <algorithm>

#include "backends/cuda/gemm/moe_tc_weights.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/q4_ops.h"
#include "backends/cuda/models/qwen4exp/q4_prefill.h"
#include "base/env.h"

namespace tona::cuda {

// Overlap the first two staged batches of a layer's non-resident experts with sweep_attn on copy_stream_
void Q4PrefillEngine::tail_prefetch(uint32_t l, Q4OffloadEngine* offload) {
    tail_pref_.clear();
    if (!offload || w_.resident()) return;
    for (int e = 0; e < static_cast<int>(h_.n_expert); ++e)
        if (offload->lookup_slot(l, e) < 0) tail_pref_.push_back(e);
    if (tail_pref_.empty()) return;
    const size_t B = static_cast<size_t>(q4_stage_batch());
    const HostLayerExps& he = w_.layers()[l].host_exps;
    cuda_check(cudaStreamWaitEvent(copy_stream_.get(), ev_free_[0], 0), "q4 pf wait free");
    enqueue_host_batch(he, tail_pref_, 0, std::min(B, tail_pref_.size()), 0);
    if (tail_pref_.size() > B) {
        cuda_check(cudaStreamWaitEvent(copy_stream_.get(), ev_free_[1], 0), "q4 pf wait free");
        enqueue_host_batch(he, tail_pref_, B, std::min(B, tail_pref_.size() - B), 1);
    }
}

void Q4PrefillEngine::run_tail_vram(const DevMoe& moe, std::vector<std::vector<std::pair<int, int>>>& vram,
                                    cudaStream_t st) {
    for (int c = 0; c < sw_.n_chunks; ++c) {
        if (vram[static_cast<size_t>(c)].empty()) continue;
        bind_lane(c);
        buckets_.swap(tail_buckets_[static_cast<size_t>(cur_)]);
        GxWeights gw{};
        if (gx_from_tc(tc_weights_resident(moe), gw) && run_grouped(moe, gw, vram[static_cast<size_t>(c)], st))
            vram[static_cast<size_t>(c)].clear();
        for (const auto& [e, slot] : vram[static_cast<size_t>(c)]) {
            const ExpPtrs ep{moe.gate_exps.ptr() + static_cast<int64_t>(slot) * moe.gate_exps.exp_bytes,
                             moe.up_exps.ptr() + static_cast<int64_t>(slot) * moe.up_exps.exp_bytes,
                             moe.down_exps.ptr() + static_cast<int64_t>(slot) * moe.down_exps.exp_bytes};
            run_one_expert(moe, ep, buckets_[e], st);
        }
        buckets_.swap(tail_buckets_[static_cast<size_t>(cur_)]);
    }
}

void Q4PrefillEngine::run_staged_tail_slot(const DevMoe& moe, const std::vector<int>& host_union, int slot, size_t base,
                                           size_t cnt, cudaStream_t st) {
    const uint8_t* raw = m_.stage_raw[slot];
    cuda_check(cudaStreamWaitEvent(st, ev_stage_[slot], 0), "q4 pf wait stage");
    GxWeights gw{};
    const bool grouped = gx_from_tc(tc_weights_staged(moe, raw, stage_exp_stride_, stage_up_off_, stage_down_off_), gw);
    for (int c = 0; c < sw_.n_chunks; ++c) {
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
    cuda_check(cudaEventRecord(ev_free_[slot], st), "q4 pf ev_free");
}

// Remaining staged batches starting at start (2*B): each slot is already queued two batches ahead on copy_stream_
void Q4PrefillEngine::run_staged_tail(const DevMoe& moe, const HostLayerExps& he, const std::vector<int>& host_union,
                                      size_t start, cudaStream_t st) {
    const size_t B = static_cast<size_t>(q4_stage_batch());
    for (size_t base = start; base < host_union.size(); base += B) {
        const int cur = static_cast<int>((base / B) & 1);
        run_staged_tail_slot(moe, host_union, cur, base, std::min(B, host_union.size() - base), st);
        const size_t next2 = base + 2 * B;
        if (next2 < host_union.size()) {
            cuda_check(cudaStreamWaitEvent(copy_stream_.get(), ev_free_[cur], 0), "q4 pf wait free");
            enqueue_host_batch(he, host_union, next2, std::min(B, host_union.size() - next2), cur);
        }
    }
}

// Layer l for all chunks of the sweep, after their attention halves and routing were queued
void Q4PrefillEngine::moe_tail(const Q4PrefillReq& req, uint32_t l, cudaStream_t st) {
    kern::upload_quant_tables();
    const DevMoe& moe = w_.layers()[l].moe;
    const HostLayerExps& he = w_.layers()[l].host_exps;
    const int d = static_cast<int>(h_.d), n_chunks = sw_.n_chunks;
    const size_t B = static_cast<size_t>(q4_stage_batch());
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
    const size_t n0 = std::min(B, tail_pref_.size()), n1 = std::min(B, tail_pref_.size() - n0);
    std::vector<int> host_union(tail_pref_.begin(), tail_pref_.begin() + static_cast<std::ptrdiff_t>(n0 + n1));
    for (size_t i = n0 + n1; i < tail_pref_.size(); ++i)
        if (used[static_cast<size_t>(tail_pref_[i])]) host_union.push_back(tail_pref_[i]);
    if (n0 > 0) {
        run_staged_tail_slot(moe, host_union, 0, 0, n0, st);
        if (n0 + n1 < host_union.size()) {
            cuda_check(cudaStreamWaitEvent(copy_stream_.get(), ev_free_[0], 0), "q4 pf wait free");
            enqueue_host_batch(he, host_union, n0 + n1, std::min(B, host_union.size() - n0 - n1), 0);
        }
    }
    run_tail_vram(moe, vram, st);
    if (n1 > 0) {
        run_staged_tail_slot(moe, host_union, 1, n0, n1, st);
        if (n0 + n1 + B < host_union.size()) {
            cuda_check(cudaStreamWaitEvent(copy_stream_.get(), ev_free_[1], 0), "q4 pf wait free");
            enqueue_host_batch(he, host_union, n0 + n1 + B, std::min(B, host_union.size() - n0 - n1 - B), 1);
        }
    }
    run_staged_tail(moe, he, host_union, n0 + n1, st);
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
