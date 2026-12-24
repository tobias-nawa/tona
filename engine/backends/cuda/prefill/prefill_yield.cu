// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A long prefill gives way to the other conversations between two layers (the rule is core/prefill_yield.h, the same
// one HIP follows). A prefill that borrowed expert slots from the decode arena returns them for the pause: the live
// part of its workspace goes to the host, the others decode and refill those slots as usual, and on the way back the
// layers are emptied again, the workspace is restored and the early copy of the next layer starts over. Nothing is
// computed differently, so the tokens of both conversations are those of an undisturbed run.
#include <algorithm>
#include <cstdio>

#include "backends/cuda/prefill.h"
#include "base/env.h"

namespace tona::cuda {

// Layers of the arena tail the pool and, with the early copy on, the banks hold for the length of a pass
int PrefillEngine::borrowed_evict_layers() const { return early_on_ ? w_.borrow_layers() : w_.borrow_pool_layers(); }

// After layer l of a chunk of nt tokens: the rule decides, with the mean layer time so far as the guess for the next
void PrefillEngine::yield_after_layer(const PrefillReq& req, backend::PrefillYieldState& ys, cudaStream_t st,
                                      uint32_t l, int nt) {
    if (!ys.enabled() || l + 1 >= h_.n_layer) return;
    const double now = backend::yield_now_ms(*req.yield);
    ys.note_layer();
    const double mean_layer_ms = (now - ys.slice_start_ms) / ys.layers_since_yield;
    if (ys.should_yield_layer(now, l, h_.n_layer, false, mean_layer_ms))
        yield_to_others(req, ys, st, {true, l + 1, nt});
}

// Between two chunks, where no layer is half done and nothing of the workspace lives on
void PrefillEngine::yield_after_chunk(const PrefillReq& req, backend::PrefillYieldState& ys, cudaStream_t st,
                                      bool more) {
    if (!ys.enabled() || !more || !ys.should_yield_group(backend::yield_now_ms(*req.yield))) return;
    yield_to_others(req, ys, st, {false, 0, early_after_});
}

void PrefillEngine::yield_to_others(const PrefillReq& req, backend::PrefillYieldState& ys, cudaStream_t st,
                                    const YieldAt& at) {
    const double t_begin = backend::yield_now_ms(*req.yield);
    cuda_check(cudaStreamSynchronize(st), "pf yield sync");
    if (early_.enabled()) cuda_check(cudaStreamSynchronize(early_stream_.get()), "pf yield early sync");
    // The workspace from toks up to xn_f16 (the pass parameters and H) is what lives on from layer to layer
    const size_t live_bytes =
        static_cast<size_t>(reinterpret_cast<uint8_t*>(m_.xn_f16) - reinterpret_cast<uint8_t*>(m_.toks));
    const bool save = at.live;  // a prefill the others start meanwhile reuses the workspace, borrowed or not
    if (save) {
        if (yield_save_.bytes() < live_bytes) yield_save_.alloc(live_bytes);
        cuda_check(cudaMemcpy(yield_save_.as<void>(), m_.toks, live_bytes, cudaMemcpyDeviceToHost), "pf yield save");
    }
    // What a prefill the others start meanwhile overwrites
    const int visit = visit_, after = early_after_;
    const bool on = early_on_;
    OffloadEngine* offload = early_offload_;
    const double t_out = backend::yield_now_ms(*req.yield);
    const double took_ms = t_begin - ys.slice_start_ms;
    req.yield->fn(req.yield->fixed_window ? 0.0 : took_ms);
    const double t_back = backend::yield_now_ms(*req.yield);
    visit_ = visit, early_after_ = after, early_on_ = on, early_offload_ = offload;
    if (borrowed_) {
        req.offload->evict_layers(static_cast<int>(h_.n_layer) - w_.borrow_layers(), borrowed_evict_layers());
    }
    if (save) {
        cuda_check(cudaMemcpy(m_.toks, yield_save_.as<void>(), live_bytes, cudaMemcpyHostToDevice), "pf yield restore");
    }
    early_.layer[0] = early_.layer[1] = -1;
    if (early_on_) early_issue(at.next_layer, at.next_tokens, visit_);
    const double t_end = backend::yield_now_ms(*req.yield);
    ys.note_yield(t_back, (t_out - t_begin) + (t_end - t_back));
    if (tona::env::flag("TONA_PF_DEBUG")) {
        std::fprintf(stderr, "Prefill yield before layer %u: slice %.0f ms, others %.0f ms, overhead %.1f ms\n",
                     at.next_layer, took_ms, t_back - t_begin, t_end - t_back);
    }
}

}  // namespace tona::cuda
