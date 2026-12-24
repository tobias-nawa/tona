// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Stash and restore of a Qwen4Exp sequence: recurrent state, the KV cells of the QSA layers (VRAM part and pinned host
// part, one snapshot layout) and the indexer pools.
#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "backends/cuda/kv_pieces.h"
#include "backends/cuda/models/qwen4exp/q4_runner.h"
#include "backends/cuda/models/qwen4exp/q4_seq.h"
#include "core/image_rows.h"
#include "core/memory/snap_layout.h"

namespace tona::cuda {

std::vector<KvPlane> q4_kv_planes(const Q4SeqState& s, const Q4SeqLayout& l) {
    return kv_planes_of(s, l.n_qsa, [&](size_t) { return l.kv_k_one(); }, [&](size_t) { return l.kv_v_one(); });
}

// The saved state and the indexer pools: the pools are small next to the rows and stay in RAM with the head
void stash_q4_seq_head(const Q4SeqState& s, const Hparams& h, const Q4SeqLayout& l, backend::HostSnap& out,
                       cudaStream_t st) {
    if (!s.has_saved) throw std::runtime_error("CUDA q4 stash: no save_state() active");
    out.pos = s.snap_pos;
    out.tokens = s.snap_tokens;
    out.rope_delta = s.snap_rope_delta;
    out.commit = 0;
    out.parity = 0;
    out.kv.clear();
    out.dring.clear();
    out.state.resize(l.recurrent);
    if (l.recurrent > 0) {
        cuda_check(cudaMemcpyAsync(out.state.data(), s.saved.blob.raw(), l.recurrent, cudaMemcpyDeviceToHost, st),
                   "q4 stash state");
    }
    const size_t pool_one = backend::snap_pool_bytes(s.snap_pos, h.idx_block, h.idx_dim);
    out.pool.resize(static_cast<size_t>(l.n_qsa) * pool_one);
    if (pool_one > 0) {
        for (uint32_t i = 0; i < l.n_qsa; ++i)
            cuda_check(cudaMemcpyAsync(out.pool.data() + i * pool_one, s.idx_pool[i].raw(), pool_one,
                                       cudaMemcpyDeviceToHost, st),
                       "q4 stash pool");
    }
    cuda_check(cudaStreamSynchronize(st), "q4 stash head sync");
}

// One layer in the snapshot: the K plane, then the V plane (int8 rows: K holds the whole row, V is empty)
void stash_q4_seq(const Q4SeqState& s, const Hparams& h, const Q4SeqLayout& l, backend::HostSnap& out,
                  cudaStream_t st) {
    stash_q4_seq_head(s, h, l, out, st);
    out.kv.resize(static_cast<size_t>(s.snap_pos) * l.kv_row());
    kv_planes_read(q4_kv_planes(s, l), static_cast<size_t>(s.snap_pos), out.kv.data(), st);
}

bool snap_fits_q4_seq(const Hparams& h, const Q4SeqLayout& l, const backend::HostSnap& in, int64_t max_ctx) {
    if (!backend::snap_pos_ok(in, max_ctx)) return false;
    if (in.state.size() != l.recurrent) return false;
    const size_t kv_tot = static_cast<size_t>(in.pos) * l.kv_row();
    const size_t pool_tot = static_cast<size_t>(l.n_qsa) * backend::snap_pool_bytes(in.pos, h.idx_block, h.idx_dim);
    return backend::snap_kv_pool_ok(in, kv_tot, pool_tot) && in.dring.empty();
}

void unstash_q4_seq(Q4SeqState& s, const Hparams& h, const Q4SeqLayout& l, const backend::HostSnap& in, int64_t max_ctx,
                    cudaStream_t st) {
    if (!snap_fits_q4_seq(h, l, in, max_ctx)) throw std::runtime_error("CUDA q4 unstash: snapshot mismatch");
    if (l.recurrent > 0) {
        cuda_check(cudaMemcpyAsync(s.saved.blob.raw(), in.state.data(), l.recurrent, cudaMemcpyHostToDevice, st),
                   "q4 unstash state");
        copy_q4_recurrent(s.saved, s.live, st);
    }
    const size_t pool_one = backend::snap_pool_bytes(in.pos, h.idx_block, h.idx_dim);
    if (pool_one > 0)
        for (uint32_t i = 0; i < l.n_qsa; ++i)
            cuda_check(cudaMemcpyAsync(s.idx_pool[i].raw(), in.pool.data() + i * pool_one, pool_one,
                                       cudaMemcpyHostToDevice, st),
                       "q4 unstash pool");
    kv_planes_write(q4_kv_planes(s, l), static_cast<size_t>(in.pos), in.kv_data(), st, in.kv_view != nullptr);
    cuda_check(cudaStreamSynchronize(st), "q4 unstash sync");
    s.pos = in.pos;
    s.tokens = in.tokens;
    s.has_saved = true;
    s.snap_pos = in.pos;
    s.snap_tokens = in.tokens;
    s.rope_delta = s.snap_rope_delta = in.rope_delta;
    s.has_image = s.snap_has_image = std::any_of(in.tokens.begin(), in.tokens.end(), backend::is_virtual_token);
    s.pending_nb = 0;
}

// The pieces of a file for the backend (q4_backend.cu): the head, the plane widths and the rows of one plane
void Q4Runner::stash_head(backend::HostSnap& out) const {
    stash_q4_seq_head(slots_[cur_slot_], h_, layout_, out, stream_.get());
}

std::vector<size_t> Q4Runner::stash_plane_bytes() const { return kv_widths(layout_); }

// The planes of the saved rows and the indexer pools (one plane per QSA layer, snap_pool_bytes per layer), so that
// checkpoints of one conversation share their common prefix
backend::SnapLayout Q4Runner::snap_layout() const {
    backend::SnapLayout out;
    out.kv_plane_bytes = kv_widths(layout_);
    if (layout_.n_qsa > 0 && h_.idx_dim > 0 && h_.idx_block > 0) {
        out.pool_planes = layout_.n_qsa;
        out.pool_row_bytes = static_cast<size_t>(h_.idx_dim) * sizeof(float);
        out.pool_block = h_.idx_block;
    }
    return out;
}

const uint8_t* Q4Runner::stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const {
    return kv_plane_read(q4_kv_planes(slots_[cur_slot_], layout_).at(plane), row0, rows, scratch, stream_.get());
}

}  // namespace tona::cuda
