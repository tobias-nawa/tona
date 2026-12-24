// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Storage of one conversation slot of the Coder runner: allocated on first use, freed when the server parks it.
#include <stdexcept>

#include "backends/cuda/models/qwen4exp/q4_runner.h"

namespace tona::cuda {

// Three recurrent states, the KV of the hot cells and the indexer pool of one conversation (the Coder has no stepped
// KV: a slot holds the whole planned context from its first use)
size_t Q4Runner::slot_bytes() const {
    return 3 * layout_.recurrent + static_cast<size_t>(std::min(max_ctx_, slots_[0].kv_hot)) * layout_.kv_row() +
           layout_.idx_pool_bytes(max_ctx_, h_.idx_block, h_.idx_dim);
}

size_t Q4Runner::alloc_slot_storage(int s) {
    try {
        slots_[s] = make_q4_seq(h_, layout_, max_ctx_, stream_.get());
        size_t bytes = slot_bytes();
        if (mtp_) bytes += mtp_->alloc_slot(s, stream_.get());
        stream_.sync();
        return bytes;
    } catch (...) {  // out of memory: nothing stays held by the half-made slot
        free_slot_storage(s);
        (void)cudaGetLastError();
        throw;
    }
}

void Q4Runner::free_slot_storage(int s) {
    stream_.sync();  // kernels and copies that still read the buffers
    for (int b = 0; b < backend::BMAX && !graphs_.empty(); ++b)
        graphs_[static_cast<size_t>(s) * backend::BMAX + b].reset();
    for (size_t i = 0; i < static_cast<size_t>(backend::BMAX) * h_.n_layer && !graphs_pre_.empty(); ++i)
        graphs_pre_[static_cast<size_t>(s) * backend::BMAX * h_.n_layer + i].reset();
    for (int m = 0; m < backend::BMAX - 1; ++m)
        graphs_replay_[static_cast<size_t>(s) * (backend::BMAX - 1) + m].reset();
    if (mtp_) mtp_->free_slot(s);
    slots_[s] = Q4SeqState{};
    fw_nb_[s] = 0;
}

bool Q4Runner::any_pending_pass() const {
    for (const Q4SeqState& s : slots_)
        if (s.pending_nb != 0) return true;
    return false;
}

bool Q4Runner::deactivate_slot(int s) {
    if (!life_.release(s, any_pending_pass(), [&](int k) { free_slot_storage(k); })) return false;
    if (cur_slot_ == s) cur_slot_ = 0;
    return true;
}

}  // namespace tona::cuda
