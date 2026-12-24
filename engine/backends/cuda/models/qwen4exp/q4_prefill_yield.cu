// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Coder's prefill gives way to the other conversations between two layers of a sweep (the rule is
// core/prefill_yield.h, shared with the other CUDA models and HIP). What the others' turn can reach, and what is done
// about it:
//  - The residual streams R0 of the sweep (the only data that lives on from layer to layer) go to the host. A prefill
//    the others start meanwhile runs through this same engine and overwrites them, in the borrowed arena or not.
//  - The per-run state of the engine (sweep, step, ring flags, bound lane, tokens of the sweep) is kept and put back.
//  - The expert ring may hold layers copied ahead into the arena or for experts that are in VRAM now: it starts over at
//    the next layer from the experts that are outside VRAM then. The staging buffers and the tail prefetch of a layer
//    are used up when the layer ends.
//  - Borrowed expert slots: the arena is the pool, so the tail layers are emptied again on the way back, as at the
//    start of a prefill; an answer that needs those slots reads them as experts, never as scratch.
//  - The DeltaNet state and the KV rows are those of the slot of this prefill, which the others do not touch.
// Nothing is computed differently, so the tokens of both conversations are those of an undisturbed run.
#include <algorithm>
#include <cstdio>
#include <cstring>

#include "backends/cuda/models/qwen4exp/q4_prefill.h"

namespace tona::cuda {

// What a prefill started meanwhile resets
struct Q4PrefillEngine::YieldKeep {
    Sweep sw;
    Q4PfMem m;
    int cur = 0;
    const int32_t* axes = nullptr;
    const int32_t* pool_axes = nullptr;
    size_t step = 0, sweep_end_step = 0;
    bool ring_on = false, ring_last_chunk = true;
    std::unique_ptr<PfDiag> diag;
    std::chrono::steady_clock::time_point t_run0;
    std::vector<int32_t> toks;
};

void Q4PrefillEngine::yield_after_layer(const Q4PrefillReq& req, backend::PrefillYieldState& ys, uint32_t l,
                                        cudaStream_t st) {
    if (!req.yield || !backend::yield_due_after_layer(*req.yield, ys, l, h_.n_layer)) return;
    yield_to_others(req, ys, true, step_ + 1, st);
}

// Between two sweeps nothing of the workspace lives on
void Q4PrefillEngine::yield_after_sweep(const Q4PrefillReq& req, backend::PrefillYieldState& ys, bool more,
                                        cudaStream_t st) {
    if (!req.yield || !ys.enabled() || !more || !ys.should_yield_group(backend::yield_now_ms(*req.yield))) return;
    yield_to_others(req, ys, false, step_, st);
}

void Q4PrefillEngine::yield_to_others(const Q4PrefillReq& req, backend::PrefillYieldState& ys, bool live,
                                      size_t next_step, cudaStream_t st) {
    YieldKeep keep;
    const backend::YieldTimes t = backend::hand_over(
        *req.yield, ys, [&] { park_for_others(keep, live, st); }, [&] { take_back(req, keep, live, next_step, st); });
    if (tona::env::flag("TONA_PF_DEBUG")) {
        std::fprintf(stderr, "Q4 prefill yield before step %zu: slice %.0f ms, others %.0f ms, overhead %.1f ms\n",
                     next_step, t.slice, t.others(), t.overhead());
    }
}

void Q4PrefillEngine::park_for_others(YieldKeep& k, bool live, cudaStream_t st) {
    cuda_check(cudaStreamSynchronize(st), "q4 pf yield sync");
    cuda_check(cudaStreamSynchronize(copy_stream_.get()), "q4 pf yield copy sync");
    ring_.sync();
    stage_barrier(st);  // others read and stash the host buffer: every cell of the layers done so far is in it
    stager_.require_clean("a hand-over to other conversations");
    k.sw = sw_, k.m = m_, k.cur = cur_, k.axes = cur_axes_, k.pool_axes = cur_pool_axes_;
    k.step = step_, k.sweep_end_step = sweep_end_step_, k.ring_on = ring_on_, k.ring_last_chunk = ring_last_chunk_;
    k.diag = std::move(pf_diag_), k.t_run0 = t_run0_;
    if (!live) return;
    const size_t bytes = static_cast<size_t>(sw_.span) * h_.n_hc * h_.d * sizeof(float);
    if (yield_save_.bytes() < bytes) yield_save_.alloc(bytes);
    cuda_check(cudaMemcpy(yield_save_.as<void>(), m_.R0, bytes, cudaMemcpyDeviceToHost), "q4 pf yield save");
    k.toks.assign(h_toks_.as<int32_t>(), h_toks_.as<int32_t>() + sw_.span);
}

void Q4PrefillEngine::take_back(const Q4PrefillReq& req, YieldKeep& k, bool live, size_t next_step, cudaStream_t st) {
    m_ = k.m, sw_ = std::move(k.sw), cur_ = k.cur, step_ = k.step, sweep_end_step_ = k.sweep_end_step;
    ring_on_ = k.ring_on, ring_last_chunk_ = k.ring_last_chunk;
    pf_diag_ = std::move(k.diag), t_run0_ = k.t_run0;
    if (req.offload) {
        if (borrowed_)
            req.offload->evict_tail_layers(w_.borrow_layers());
        else
            req.offload->sync_copies();
    }
    if (live) {
        std::copy(k.toks.begin(), k.toks.end(), h_toks_.as<int32_t>());
        const size_t bytes = static_cast<size_t>(sw_.span) * h_.n_hc * h_.d * sizeof(float);
        cuda_check(cudaMemcpy(m_.R0, yield_save_.as<void>(), bytes, cudaMemcpyHostToDevice), "q4 pf yield restore");
        upload_sweep_axes(req, st);
    }
    cur_axes_ = k.axes, cur_pool_axes_ = k.pool_axes;
    if (ring_on_) ring_on_ = ring_.resume(ring_lists(req.offload), ring_steps(req), next_step);
}

}  // namespace tona::cuda
