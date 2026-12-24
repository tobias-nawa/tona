// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Storage of one conversation slot of the Kolibri runner: allocated on first use, freed when the server parks it.
#include <stdexcept>

#include "backends/cuda/models/kolibri1/runner.h"

namespace tona::cuda::kolibri {

// The state, the saved state and the first step of the KV of one conversation
size_t KolibriRunner::alloc_slot_storage(int s) {
    graphs_[s] = {};
    try {
        const size_t bytes = slots_[s].alloc(h_, layout_, max_ctx_, stream_.get());
        stream_.sync();
        return bytes;
    } catch (...) {  // out of memory: nothing stays held by the half-made slot
        free_slot_storage(s);
        (void)cudaGetLastError();
        throw;
    }
}

void KolibriRunner::free_slot_storage(int s) {
    stream_.sync();  // kernels and copies that still read the buffers
    graphs_[s] = {};
    slots_[s] = KolibriSeqState{};
}

bool KolibriRunner::ensure_kv_capacity(int s, int64_t needed_pos) {
    try {
        if (!slots_[s].ensure_kv(h_, layout_, needed_pos, stream_.get())) return false;
    } catch (...) {
        graphs_[s] = {};
        throw;
    }
    graphs_[s] = {};  // the captured graphs hold the old KV pointers
    return true;
}

bool KolibriRunner::kv_reserve(int64_t positions) {
    const int s = cur_slot_;
    const bool ok = backend::kv_try_reserve([&] { return positions <= slots_[s].kv_cap; },
                                            [&] { ensure_kv_capacity(s, positions); });
    if (!ok) (void)cudaGetLastError();  // the failed cudaMalloc must not surface in the next pass
    return ok;
}

bool KolibriRunner::kv_fits(int s, int64_t positions) const {
    if (s < 0 || s >= seqs() || !life_.active(s)) return true;  // a cold slot takes its first step when it starts
    const KolibriSeqState& st = slots_[s];
    const int layers = static_cast<int>(st.own_layers.size());
    // one buffer holds all layers, so the whole old buffer lives beside the new one
    const backend::KvGrowTerms t{st.kv_cap, INT64_MAX,          max_ctx_, kv_step_init_env(),
                                 layers,    layout_.kv_own_row, 0,        layers};
    return device_free_vram() >= backend::kv_grow_vram_bytes(t, positions);
}

bool KolibriRunner::any_pending_pass() const {
    for (const KolibriSeqState& s : slots_)
        if (!s.pending.empty()) return true;
    return false;
}

bool KolibriRunner::deactivate_slot(int s) {
    if (!life_.release(s, any_pending_pass(), [&](int k) { free_slot_storage(k); })) return false;
    if (cur_slot_ == s) cur_slot_ = 0;
    return true;
}

}  // namespace tona::cuda::kolibri
