// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Stash and restore of a conversation on the Q4Runner: the trunk's rows and indexer pools and, where the model has an
// MTP head, the head's rows, pool, saved h and tracker (core/spec/mtp_stash.h), so that a restore continues the head
// where it stood and does not compute it again from position 0.
#include <stdexcept>

#include "backends/cuda/kv/kv_pieces.h"
#include "backends/cuda/models/qwen4exp/q4_runner.h"
#include "core/memory/snap_layout.h"

namespace tona::cuda {

namespace {
size_t pool_one(const Hparams& h, int64_t pos) { return backend::snap_pool_bytes(pos, h.idx_block, h.idx_dim); }
}  // namespace

std::vector<KvPlane> Q4Runner::stash_planes(int64_t rows) const {
    std::vector<KvPlane> planes = q4_kv_planes(slots_[cur_slot_], layout_);
    if (mtp_) {
        const std::vector<KvPlane> head = mtp_->stash_planes(cur_slot_, rows);
        planes.insert(planes.end(), head.begin(), head.end());
    }
    return planes;
}

// The saved h, raw rows and tracker integers behind the recurrent state, the head's pool behind the trunk's
void Q4Runner::stash_head_part(backend::HostSnap& out) const {
    const backend::HeadStashShape head = head_shape();
    if (!head.present()) return;
    out.state.resize(layout_.recurrent + head.fixed());
    mtp_->stash_saved(cur_slot_, out.state.data() + layout_.recurrent, stream_.get());
    const size_t one = pool_one(h_, out.pos);
    out.pool.resize(out.pool.size() + one);
    mtp_->stash_pool(cur_slot_, out.pool.data() + out.pool.size() - one, one, stream_.get());
    cuda_check(cudaStreamSynchronize(stream_.get()), "q4 stash head state sync");
    // A block row of the head's pool is written when the last entry of its block is computed: the rows from
    // valid / block on, the block in progress among them, hold what the device had there
    if (one > 0 && h_.idx_dim > 0 &&
        h_.idx_block > 0)  // q4_check_mtp_shapes needs the indexer; a head without one has no pool
        backend::zero_unwritten_rows(out.pool.data() + out.pool.size() - one, 0, one / (h_.idx_dim * sizeof(float)),
                                     h_.idx_dim * sizeof(float),
                                     mtp_->saved_valid(cur_slot_) / static_cast<int64_t>(h_.idx_block));
}

void Q4Runner::stash(backend::HostSnap& out) const {
    const Q4SeqState& s = slots_[cur_slot_];
    stash_q4_seq_head(s, h_, layout_, out, stream_.get());
    stash_head_part(out);
    out.kv.resize(static_cast<size_t>(s.snap_pos) * (layout_.kv_row() + head_shape().row()));
    kv_planes_read(stash_planes(s.snap_pos), static_cast<size_t>(s.snap_pos), out.kv.data(), stream_.get());
    if (mtp_)
        backend::zero_unwritten_head_rows(out.kv.data(), static_cast<size_t>(s.snap_pos), layout_.kv_row(),
                                          head_shape(), mtp_->saved_valid(cur_slot_));
}

// The pieces of a file for the backend (q4_backend.cu): the head, the plane widths and the rows of one plane
void Q4Runner::stash_head(backend::HostSnap& out) const {
    stash_q4_seq_head(slots_[cur_slot_], h_, layout_, out, stream_.get());
    stash_head_part(out);
}

std::vector<size_t> Q4Runner::stash_plane_bytes() const {
    return backend::planes_with_head(kv_widths(layout_), head_shape());
}

// The planes of the saved rows and the indexer pools (one plane per QSA layer and one for the head, snap_pool_bytes
// each), so that checkpoints of one conversation share their common prefix
backend::SnapLayout Q4Runner::snap_layout() const {
    backend::SnapLayout out;
    out.kv_plane_bytes = stash_plane_bytes();
    if (layout_.n_qsa > 0 && h_.idx_dim > 0 && h_.idx_block > 0) {
        out.pool_planes = layout_.n_qsa + (head_shape().present() ? 1 : 0);
        out.pool_row_bytes = static_cast<size_t>(h_.idx_dim) * sizeof(float);
        out.pool_block = h_.idx_block;
    }
    return out;
}

const uint8_t* Q4Runner::stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const {
    kv_plane_read(stash_planes(slots_[cur_slot_].snap_pos).at(plane), row0, rows, scratch, stream_.get());
    if (mtp_ && plane >= kv_widths(layout_).size())  // a plane of the head
        backend::zero_unwritten_rows(scratch, row0, rows, stash_plane_bytes().at(plane), mtp_->saved_valid(cur_slot_));
    return scratch;
}

size_t Q4Runner::stash_bytes() const {
    const Q4SeqState& s = slots_[cur_slot_];
    if (!s.has_saved) return 0;
    const backend::HeadStashShape head = head_shape();
    const size_t pools = (static_cast<size_t>(layout_.n_qsa) + (head.present() ? 1 : 0)) * pool_one(h_, s.snap_pos);
    return backend::stash_bytes_with(layout_.recurrent, static_cast<size_t>(s.snap_pos), layout_.kv_row(), pools, head);
}

bool Q4Runner::snap_fits(const backend::HostSnap& in) const {
    return snap_fits_q4_seq(h_, layout_, in, {max_ctx_, head_shape()});
}

void Q4Runner::unstash(const backend::HostSnap& in) {
    if (snap_fits(in)) {
        ensure_kv_capacity(cur_slot_, in.pos);
        if (mtp_) mtp_->ensure_kv(cur_slot_, in.pos, stream_.get());
    }
    unstash_q4_seq(slots_[cur_slot_], h_, layout_, in, {max_ctx_, head_shape()}, stream_.get());
    fw_nb_[cur_slot_] = 0;
    if (!mtp_) return;
    const bool with_head =
        backend::classify_snapshot(in.state.size(), in.kv_size(), static_cast<size_t>(in.pos), layout_.recurrent,
                                   layout_.kv_row(), head_shape()) == backend::HeadIn::kHead;
    if (with_head) {
        const std::vector<KvPlane> head = mtp_->stash_planes(cur_slot_, in.pos);
        const size_t one = pool_one(h_, in.pos);
        kv_planes_write(head, static_cast<size_t>(in.pos),
                        in.kv_data() + static_cast<size_t>(in.pos) * layout_.kv_row(), stream_.get(),
                        in.kv_view != nullptr);
        mtp_->unstash_pool(cur_slot_, in.pool.data() + static_cast<size_t>(layout_.n_qsa) * one, one, stream_.get());
        mtp_->unstash_saved(cur_slot_, in.state.data() + layout_.recurrent, in.pos, stream_.get());
    } else {
        mtp_->on_unstash(cur_slot_, stream_.get());
    }
    stream_.sync();
}

}  // namespace tona::cuda
