// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Bolt's prefill gives way to the other conversations between two layers of a chunk (the rule is
// core/prefill_yield.h, shared with the other CUDA models and HIP). What the others' turn can reach:
//  - The residual R of the chunk is the only data that lives on from layer to layer (every layer starts with its norm
//    into xn and xn16). A prefill the others start meanwhile runs through this same engine and overwrites it, in the
//    borrowed arena or not, so the rows of the chunk go to the host and come back.
//  - The Mamba-2 conv and SSM state and the KV rows belong to the slot of this prefill; the others work on their own
//    slot. The pause comes between two blocks, where each state is that of the end of one block.
//  - The feature window of the DFlash drafter is one buffer for every prefill. The drafter exists only with one slot
//    (nh_backend.cu), so a prefill that taps features has no one to give way to and does not yield.
//  - The expert staging and the host lists of a block are used up when the block ends; the copy and expert streams
//    are waited for before the pause.
//  - Borrowed expert slots: the arena is the pool, so the tail layers are emptied again on the way back, as at the
//    start of a prefill.
// Nothing is computed differently, so the tokens of both conversations are those of an undisturbed run.
#include <cstdio>

#include "backends/cuda/models/nemotron_h/nh_prefill.h"
#include "base/env.h"

namespace tona::cuda {

void NhPrefillEngine::yield_after_layer(const NhPrefillRunReq& req, backend::PrefillYieldState& ys, uint32_t l, int nt,
                                        cudaStream_t st) {
    if (!req.yield || req.taps || !backend::yield_due_after_layer(*req.yield, ys, l, h_.n_layer)) return;
    yield_to_others(req, ys, nt, st);
}

// Between two chunks no residual lives on
void NhPrefillEngine::yield_after_chunk(const NhPrefillRunReq& req, backend::PrefillYieldState& ys, bool more,
                                        cudaStream_t st) {
    if (!req.yield || req.taps || !ys.enabled() || !more || !ys.should_yield_group(backend::yield_now_ms(*req.yield)))
        return;
    yield_to_others(req, ys, 0, st);
}

void NhPrefillEngine::yield_to_others(const NhPrefillRunReq& req, backend::PrefillYieldState& ys, int live_tokens,
                                      cudaStream_t st) {
    const size_t bytes = static_cast<size_t>(live_tokens) * h_.d * sizeof(float);
    const backend::YieldTimes t = backend::hand_over(
        *req.yield, ys,
        [&] {
            cuda_check(cudaStreamSynchronize(st), "nh pf yield sync");
            stage_.barrier(st);  // others read and stash the host buffer: the layers done so far are in it
            stage_.require_clean("a hand-over to other conversations");
            cuda_check(cudaStreamSynchronize(copy_stream_.get()), "nh pf yield copy sync");
            if (bytes == 0) return;
            if (yield_save_.bytes() < bytes) yield_save_.alloc(bytes);
            cuda_check(cudaMemcpy(yield_save_.as<void>(), m_.R, bytes, cudaMemcpyDeviceToHost), "nh pf yield save");
        },
        [&] {
            if (borrow_ && req.offload && w_.borrow_layers() > 0) req.offload->evict_tail_layers(w_.borrow_layers());
            if (bytes == 0) return;
            cuda_check(cudaMemcpy(m_.R, yield_save_.as<void>(), bytes, cudaMemcpyHostToDevice), "nh pf yield restore");
        });
    if (tona::env::flag("TONA_PF_DEBUG")) {
        std::fprintf(stderr, "Bolt prefill yield: slice %.0f ms, others %.0f ms, overhead %.1f ms\n", t.slice,
                     t.others(), t.overhead());
    }
}

}  // namespace tona::cuda
