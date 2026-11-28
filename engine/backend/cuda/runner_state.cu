// Sequence commit, reset, recovery, checkpoint, and stash/unstash methods of Runner.
#include <stdexcept>

#include "backend/cuda/runner.h"

namespace tona::cuda {

void Runner::commit(int m) {
    SeqState& s = slots_[cur_slot_];
    if (m < 1 || m > s.pending_nb) throw std::logic_error("CUDA backend: commit outside 1..nb");
    if (m < s.pending_nb) {
        copy_recurrent(s.backup, s.live, stream_.get());
        run_slot(cur_slot_, s.pending_tokens, m, nullptr, false);
    }
    for (int i = 0; i < m; ++i) s.tokens.push_back(s.pending_tokens[i]);
    s.pos += m;
    s.pending_nb = 0;
}

void Runner::reset() {
    clear_seq(slots_[cur_slot_], stream_.get());
    stream_.sync();
}

void Runner::recover() {
    (void)cudaGetLastError();
    if (offload_) offload_->sync_copies();
    for (auto& g : graphs_) g.reset();
    for (auto& g : graphs_pre_) g.reset();
    reset();
}

void Runner::save_state() {
    SeqState& s = slots_[cur_slot_];
    if (s.pending_nb != 0) throw std::logic_error("CUDA backend: save_state with uncommitted pass");
    copy_recurrent(s.live, s.saved, stream_.get());
    stream_.sync();
    s.has_saved = true;
    s.snap_pos = s.pos;
    s.snap_tokens = s.tokens;
}

void Runner::load_state() {
    SeqState& s = slots_[cur_slot_];
    if (!s.has_saved) throw std::logic_error("CUDA backend: load_state without save_state");
    copy_recurrent(s.saved, s.live, stream_.get());
    stream_.sync();
    s.pos = s.snap_pos;
    s.tokens = s.snap_tokens;
    s.pending_nb = 0;
}

void Runner::stash(backend::HostSnap& out) const { stash_seq(slots_[cur_slot_], layout_, out, stream_.get()); }

size_t Runner::stash_bytes() const {
    const SeqState& s = slots_[cur_slot_];
    if (!s.has_saved) return 0;
    return layout_.recurrent + static_cast<size_t>(s.snap_pos) * layout_.kv_row();
}

void Runner::unstash(const backend::HostSnap& in) {
    unstash_seq(slots_[cur_slot_], layout_, in, max_ctx_, stream_.get());
}

bool Runner::snap_fits(const backend::HostSnap& in) const { return snap_fits_seq(layout_, in, max_ctx_); }

void Runner::use_slot(int s) {
    if (s < 0 || s >= seqs()) throw std::logic_error("CUDA backend: slot index out of range");
    cur_slot_ = s;
}

}  // namespace tona::cuda
