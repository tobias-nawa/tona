// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Storage of one conversation slot of the Kolibri runner: allocated on first use, freed when the server parks it.
#include <stdexcept>

#include "backends/cuda/models/kolibri1/runner.h"

namespace tona::cuda::kolibri {

// The state, the saved state and the whole planned KV of one conversation (the KV is not stepped)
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
