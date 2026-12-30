// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Storage of one conversation slot of the Coder runner: allocated on first use, grown in steps, freed when the server
// parks it, and the state operations that change its size (reset, unstash).
#include <stdexcept>

#include "backends/cuda/models/qwen4exp/q4_runner.h"
#include "backends/cuda/vmm/pool_helpers.h"

namespace tona::cuda {

// Three recurrent states, the indexer pool, and (when KV is not on SlotPool pages) the hot-cell KV of one slot
size_t Q4Runner::slot_bytes(int s) const {
    const size_t kv =
        kv_pages_ ? 0 : static_cast<size_t>(std::min(slots_[s].kv_cap, slots_[s].kv_hot)) * layout_.kv_row();
    return 3 * layout_.recurrent + kv + layout_.idx_pool_bytes(max_ctx_, h_.idx_block, h_.idx_dim);
}

void Q4Runner::invalidate_slot_graphs(int s) {
    for (int b = 0; b < backend::BMAX && !graphs_.empty(); ++b)
        graphs_[static_cast<size_t>(s) * backend::BMAX + b].reset();
    for (size_t i = 0; i < static_cast<size_t>(backend::BMAX) * h_.n_layer && !graphs_pre_.empty(); ++i)
        graphs_pre_[static_cast<size_t>(s) * backend::BMAX * h_.n_layer + i].reset();
    for (int m = 0; m < backend::BMAX - 1 && !graphs_replay_.empty(); ++m)
        graphs_replay_[static_cast<size_t>(s) * (backend::BMAX - 1) + m].reset();
}

bool Q4Runner::ensure_kv_capacity(int s, int64_t needed_pos) {
    try {
        if (!ensure_q4_seq_kv(slots_[s], layout_, needed_pos, max_ctx_, stream_.get())) return false;
    } catch (...) {
        invalidate_slot_graphs(s);
        throw;
    }
    invalidate_slot_graphs(s);
    return true;
}

bool Q4Runner::kv_reserve(int64_t positions) {
    const int s = cur_slot_;
    const bool ok = backend::kv_try_reserve(
        [&] { return positions <= slots_[s].kv_cap && (!mtp_ || positions <= mtp_->slot_kv_cap(s)); },
        [&] {
            ensure_kv_capacity(s, positions);
            if (mtp_) mtp_->ensure_kv(s, positions, stream_.get());
        });
    if (!ok) (void)cudaGetLastError();  // the failed cudaMalloc must not surface in the next pass
    return ok;
}

bool Q4Runner::kv_fits(int s, int64_t positions) const {
    if (s < 0 || s >= seqs()) return true;
    const bool cold = !life_.active(s);  // a parked chat that comes back needs its rows at once, not the first step
    const Q4SeqState& st = slots_[s];
    const size_t non_kv =
        (cold ? 3 * layout_.recurrent + layout_.idx_pool_bytes(max_ctx_, h_.idx_block, h_.idx_dim) : 0) +
        (mtp_ ? mtp_->kv_fits_bytes(s, positions) : 0);
    if (kv_pages_) {
        SlotPool* pool = w_.slot_pool_mut();
        if (!pool) return false;
        const int64_t new_cells =
            paged_kv_target_cells(cold ? 0 : st.kv_cap, layout_.kv_hot, max_ctx_, kv_step_init_env(), positions);
        const std::vector<size_t> k_cells(layout_.n_qsa, layout_.kv_k_one());
        const std::vector<size_t> v_cells(layout_.n_qsa, layout_.kv_v_one());
        if (!kv_pages_delta_fits(*pool, cold ? nullptr : st.kv_ranges, k_cells, v_cells, new_cells)) return false;
        return backend::kv_bytes_fit(non_kv, [] { return device_free_vram(); });
    }
    const backend::KvGrowTerms t{
        cold ? 0 : st.kv_cap, layout_.kv_hot,    max_ctx_, kv_step_init_env(), static_cast<int>(layout_.n_qsa),
        layout_.kv_k_one(),   layout_.kv_v_one()};
    const size_t need = backend::kv_grow_vram_bytes(t, positions) + non_kv;
    return backend::kv_bytes_fit(need, [] { return device_free_vram(); });
}

void Q4Runner::init_kv_pages() {
    SlotPool* pool = w_.slot_pool_mut();
    if (pool == nullptr) return;
    kv_pages_ = std::make_unique<KvPages>(
        *pool, [this] { quiesce_for_pages(); },
        [this](size_t l, int n) {
            if (offload_) offload_->resize_cache(static_cast<uint32_t>(l), n);
        });
}

void Q4Runner::quiesce_for_pages() {
    stream_.sync();
    if (offload_) offload_->sync_copies();
}

size_t Q4Runner::alloc_slot_storage(int s) {
    try {
        slots_[s] = make_q4_seq(h_, layout_, max_ctx_, stream_.get(), kv_pages_.get(), static_cast<size_t>(s));
        size_t bytes = slot_bytes(s);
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
    (void)cudaStreamSynchronize(stream_.get());  // non-throwing: safe when called from catch (...)
    invalidate_slot_graphs(s);
    if (mtp_) mtp_->free_slot(s);
    release_q4_seq_kv(slots_[s]);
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

void Q4Runner::reset() {
    clear_q4_seq(slots_[cur_slot_], stream_.get());
    try {
        if (shrink_q4_seq_kv(slots_[cur_slot_], layout_, max_ctx_)) invalidate_slot_graphs(cur_slot_);
    } catch (...) {
        invalidate_slot_graphs(cur_slot_);
        throw;
    }
    fw_nb_[cur_slot_] = 0;
    if (mtp_) mtp_->on_reset(cur_slot_, stream_.get());
    stream_.sync();
}

}  // namespace tona::cuda
