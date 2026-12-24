// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Restore points and stashed state: save and load the state in VRAM, stash it to and from the host, reset.
#include <algorithm>
#include <chrono>
#include <cstring>

#include "backends/hip/platform/guarded_copy.h"
#include "backends/hip/runtime/mega.h"
#include "backends/hip/runtime/mega_util.h"
#include "base/stall.h"
#include "core/memory/snap_layout.h"
#include "core/spec/mtp_stash.h"
#include "models/qwen35moe/qwen35moe.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::gpu {

// KV and pool per QSA layer (device), the MTP head behind them; same order as kv_hptr_
std::vector<std::pair<uint8_t*, float*>> Mega::qsa_bufs() const {
    std::vector<std::pair<uint8_t*, float*>> v;
    for (uint32_t l = 0; l < moe_.n_blocks(); l++)
        if (moe_.has_kv(l) && pf_[l].attn.kv) v.emplace_back(pf_[l].attn.kv, pf_[l].attn.idx.pool);
    if (mtp_on_) v.emplace_back(mtp_kv_, mtp_pool_);
    return v;
}

namespace {
// Bytes of the indexer pool of one layer at pos rows; 0 for full attention
size_t pool_bytes_of(const MoeShape& h, int64_t pos) {
    return h.idx_dim ? backend::snap_pool_bytes(pos, h.idx_block, h.idx_dim) : 0;
}

// Bytes behind the device state of a snapshot: the tracker's integers of the head
size_t head_tail_bytes(bool mtp_on) { return mtp_on ? backend::kHeadSavedBytes : 0; }

// The head's rows of a snapshot that its entries have not written (core/spec/mtp_stash.h): the K and V rows from the
// restore point's `valid` on, and the pool rows of the blocks that are not complete by then (block in progress
// included), are zero in the host copy, so that the bytes of the head's planes depend on the prefix alone
void zero_head_kv(uint8_t* plane, size_t rows, size_t row_bytes, int64_t valid) {
    backend::zero_unwritten_rows(plane, 0, rows, row_bytes, valid);
}

void zero_head_pool(uint8_t* plane, const MoeShape& h, size_t pool_bytes, int64_t valid) {
    if (pool_bytes == 0 || h.idx_dim == 0 || h.idx_block == 0) return;  // a head without an indexer has no pool
    const size_t row = static_cast<size_t>(h.idx_dim) * sizeof(float);
    backend::zero_unwritten_rows(plane, 0, pool_bytes / row, row, valid / static_cast<int64_t>(h.idx_block));
}

// Queue VRAM portion and memcpy pinned RAM portion of one layer's KV for stash (to_host=true) or unstash.
struct KvLayerTransfer {
    uint8_t* snap_dst = nullptr;
    uint8_t* dev_kv = nullptr;
    uint8_t* host_kv = nullptr;
    size_t kvb = 0;
    size_t hot_bytes = 0;
    bool to_host = true;
};

void queue_kv_layer(std::vector<GuardedCopy::Region>& regions, const KvLayerTransfer& t) {
    if (t.kvb == 0) return;
    if (!t.host_kv) {
        regions.push_back({t.snap_dst, t.dev_kv, t.kvb});
        return;
    }
    if (t.hot_bytes > 0) regions.push_back({t.snap_dst, t.dev_kv, t.hot_bytes});
    if (t.kvb <= t.hot_bytes) return;
    const size_t cold = t.kvb - t.hot_bytes;
    if (t.to_host)
        std::memcpy(t.snap_dst + t.hot_bytes, t.host_kv, cold);
    else
        std::memcpy(t.host_kv, t.snap_dst + t.hot_bytes, cold);
}
}  // namespace

// Bytes of the first pos rows of KV buffer i (of n, the MTP layer last) that sit in VRAM although the layer has a
// pinned part: the cells before the split (kv_place.h); 0 for a layer entirely in RAM
size_t Mega::kv_vram_bytes(size_t i, size_t n, int64_t pos) const {
    if (!kv_split_.planned()) return 0;
    const int64_t cells = kv_split_.cells_in_vram(i, n - (mtp_on_ ? 1 : 0), max_ctx_);
    return (size_t)std::min(pos, cells) * (size_t)kv_row_;
}

const std::vector<int32_t>& Mega::snap_tokens_of(int s) const {
    static const std::vector<int32_t> none;
    if (s == cur_slot_) return snap_valid_ ? snap_tokens_ : none;
    return s >= 0 && s < (int)seq_host_.size() && seq_host_[s].snap_valid ? seq_host_[s].snap_tokens : none;
}

std::string Mega::batch_info() const {
    return std::to_string(kblocks_[1]) + " blocks (max " + std::to_string(kmax_[1]) + ", " + std::to_string(kvgpr_[1]) +
           " VGPRs)";
}

// Pinned copy of the drafter ring (allocated on first use)
void Mega::ensure_snap_dring(size_t bytes) {
    if (snap_dring_) return;
    HIPCHECK(trace::host_malloc(reinterpret_cast<void**>(&snap_dring_), bytes, hipHostMallocDefault));
    pin_allocs_.push_back(snap_dring_);
}

void Mega::save_drafter_ring() {
    ensure_snap_dring(dring_bytes());
    size_t db = 0;
    for (const auto& [p, bytes] : dring_bufs_) {
        HIPCHECK(hipMemcpyAsync(snap_dring_ + db, p, bytes, hipMemcpyDeviceToHost, nullptr));
        db += bytes;
    }
}

void Mega::load_drafter_ring() {
    const DringLoadAction da = dring_load_action(!dring_bufs_.empty(), snap_dring_valid_, snap_dring_ != nullptr);
    if (da == DringLoadAction::RestoreFromSnap) {
        size_t db = 0;
        for (const auto& [p, bytes] : dring_bufs_) {
            HIPCHECK(hipMemcpyAsync(p, snap_dring_ + db, bytes, hipMemcpyHostToDevice, nullptr));
            db += bytes;
        }
    } else if (da == DringLoadAction::ZeroVram) {
        for (const auto& [p, bytes] : dring_bufs_) HIPCHECK(hipMemsetAsync(p, 0, bytes, nullptr));
    }
}

void Mega::save_state() {
    if (awaiting_commit_) throw std::runtime_error("gpu::Mega: save_state before commit");
    size_t off = 0;
    for (const auto& [p, bytes] : state_bufs_) {
        HIPCHECK(hipMemcpyAsync(snap_ + off, p, bytes, hipMemcpyDefault, nullptr));
        off += bytes;
    }
    // Drafter ring: the generation after the restore point overwrites places that the window there still needs
    snap_dring_valid_ = false;
    if (!dring_bufs_.empty()) save_drafter_ring();
    beat("save-state", -1);
    HIPCHECK(hipStreamSynchronize(nullptr));
    snap_pos_ = pos_, snap_tokens_ = tokens_, snap_commit_ = pending_commit_, snap_parity_ = parity_;
    rope_.snap_delta = rope_.delta;
    mtrk_.on_save();
    snap_dring_valid_ = !dring_bufs_.empty();
    snap_valid_ = true;
}

void Mega::load_state() {
    if (!snap_valid_ || awaiting_commit_)
        throw std::runtime_error("gpu::Mega: load_state without a restore point or before commit");
    size_t off = 0;
    for (const auto& [p, bytes] : state_bufs_) {
        HIPCHECK(hipMemcpyAsync(p, snap_ + off, bytes, hipMemcpyDefault, nullptr));
        off += bytes;
    }
    load_drafter_ring();
    beat("load-state", -1);
    if (!GuardedCopy::get().wait_idle({nullptr}, backend::chunk_deadline_s(state_bytes()), nullptr))
        throw backend::CopyStalled("gpu::Mega: load_state stalled");
    pos_ = snap_pos_, tokens_ = snap_tokens_, pending_commit_ = snap_commit_, parity_ = snap_parity_;
    rope_.delta = rope_.snap_delta;
    mtrk_.on_load(pos_);
    trunk_ok_ = false;
    batch_.clear();
}

// Stash and unstash run on the engine thread, the one that serves the mailbox of k_mega inside forward() and returns
// only when the kernel has ended (serve_pass, mega_serve.cpp). The kernel therefore never waits for the CPU while we
// are here, and the polling below is not the blocking call that AGENTS.md forbids in that state.
//
// The copies take at most chunk_deadline_s per chunk. On a stall the stash gives its host memory back (the measured
// way out, backend/stall.h), waits for the copy to end and throws CopyStalled: the caller carries on without it.
void Mega::stash(HostSnap& s) const {
    if (!snap_valid_) throw std::runtime_error("gpu::Mega: stash without a restore point");
    GuardedCopy& gc = GuardedCopy::get();
    const auto release = [&s] { s = HostSnap{}; };
    if (!gc.wait_idle({nullptr, pre_st_, pf_cs_}, backend::STREAM_IDLE_S, nullptr))
        throw backend::CopyStalled("gpu::Mega: stash stalled");
    s.tokens = snap_tokens_, s.pos = snap_pos_, s.commit = snap_commit_, s.parity = snap_parity_;
    s.rope_delta = rope_.snap_delta;
    size_t sb = 0;
    for (const auto& [p, bytes] : state_bufs_) sb += bytes;
    const size_t kvb = (size_t)snap_pos_ * kv_row_, poolb = pool_bytes_of(h_, snap_pos_);
    const auto qsa = qsa_bufs();
    const auto t_alloc = std::chrono::steady_clock::now();
    s.state.resize(sb + head_tail_bytes(mtp_on_)), s.kv.resize(qsa.size() * kvb), s.pool.resize(qsa.size() * poolb);
    if (gc.prof_on())
        gc.prof_add_setup(std::chrono::duration<double>(std::chrono::steady_clock::now() - t_alloc).count());
    // One pipeline for all regions: state, then KV rows and indexer pool of every QSA layer
    std::vector<GuardedCopy::Region> regions{{s.state.data(), snap_, sb}};
    for (size_t i = 0; i < qsa.size(); i++) {
        uint8_t* hptr = !kv_hptr_.empty() ? kv_hptr_[i] : nullptr;
        const size_t hb = hptr ? kv_vram_bytes(i, qsa.size(), snap_pos_) : 0;
        queue_kv_layer(regions, {s.kv.data() + i * kvb, qsa[i].first, hptr, kvb, hb, true});
        if (poolb) regions.push_back({s.pool.data() + i * poolb, qsa[i].second, poolb});
    }
    // HostSnap::state/kv/pool are not zero-filled (backend.h): they are complete only if this copy succeeded. Any other
    // way out gives them back, so no half-written snapshot can reach a restore or a checkpoint file.
    try {
        if (!gc.to_host(regions, release)) throw backend::CopyStalled("gpu::Mega: stash copy stalled");
    } catch (...) {
        s = HostSnap{};
        throw;
    }
    if (mtp_on_) {
        backend::put_head_saved(s.state.data() + sb, {mtrk_.snap_valid, mtrk_.snap_hlast_pos});
        zero_head_kv(s.kv.data() + (qsa.size() - 1) * kvb, snap_pos_, kv_row_, mtrk_.snap_valid);
        if (poolb) zero_head_pool(s.pool.data() + (qsa.size() - 1) * poolb, h_, poolb, mtrk_.snap_valid);
    }
    const size_t db = dring_stash_bytes(snap_dring_valid_, snap_dring_ != nullptr, dring_bytes());
    if (db > 0)
        s.dring.assign(snap_dring_, snap_dring_ + db);
    else
        s.dring.clear();
    gc.prof_report("stash");
}

// The restore point without its KV rows (state, indexer pool, drafter ring), for a file written in pieces. Same
// waiting and copy rules as stash(); the planes follow through stash_kv_rows().
void Mega::stash_head(HostSnap& s) const {
    if (!snap_valid_) throw std::runtime_error("gpu::Mega: stash without a restore point");
    GuardedCopy& gc = GuardedCopy::get();
    if (!gc.wait_idle({nullptr, pre_st_, pf_cs_}, backend::STREAM_IDLE_S, nullptr))
        throw backend::CopyStalled("gpu::Mega: stash stalled");
    s.tokens = snap_tokens_, s.pos = snap_pos_, s.commit = snap_commit_, s.parity = snap_parity_;
    s.rope_delta = rope_.snap_delta;
    const size_t sb = state_bytes() - head_tail_bytes(mtp_on_), poolb = pool_bytes_of(h_, snap_pos_);
    const auto qsa = qsa_bufs();
    s.state.resize(sb + head_tail_bytes(mtp_on_)), s.pool.resize(qsa.size() * poolb), s.kv.clear();
    std::vector<GuardedCopy::Region> regions{{s.state.data(), snap_, sb}};
    if (poolb)
        for (size_t i = 0; i < qsa.size(); i++) regions.push_back({s.pool.data() + i * poolb, qsa[i].second, poolb});
    try {
        if (!gc.to_host(regions, [&s] { s = HostSnap{}; })) throw backend::CopyStalled("gpu::Mega: stash copy stalled");
    } catch (...) {
        s = HostSnap{};
        throw;
    }
    if (mtp_on_) backend::put_head_saved(s.state.data() + sb, {mtrk_.snap_valid, mtrk_.snap_hlast_pos});
    if (mtp_on_ && poolb) zero_head_pool(s.pool.data() + (qsa.size() - 1) * poolb, h_, poolb, mtrk_.snap_valid);
    const size_t db = dring_stash_bytes(snap_dring_valid_, snap_dring_ != nullptr, dring_bytes());
    if (db > 0)
        s.dring.assign(snap_dring_, snap_dring_ + db);
    else
        s.dring.clear();
}

std::vector<size_t> Mega::stash_plane_bytes() const { return std::vector<size_t>(qsa_bufs().size(), kv_row_); }

// Rows [row0, row0 + rows) of QSA layer `plane`: the VRAM part through the bounce buffers of GuardedCopy (pinned, a
// time limit per chunk, never a blocking HIP call), the pinned-RAM part of a split layer by memcpy or, when the piece
// lies wholly there, in place. Only the engine thread calls it, between passes, as stash() does: no kernel runs or
// waits for the CPU then (a pass has read back its tokens before the engine thread goes on), and the rows below the
// restore point come from passes that are complete. The wait for idle streams below makes that a check, not a hope.
const uint8_t* Mega::stash_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* scratch) const {
    const auto qsa = qsa_bufs();
    uint8_t* hptr = !kv_hptr_.empty() ? kv_hptr_[plane] : nullptr;
    const size_t b0 = row0 * kv_row_, len = rows * kv_row_;
    const size_t hot = hptr ? kv_vram_bytes(plane, qsa.size(), snap_pos_) : b0 + len;
    // The head's plane (the last): the rows from the restore point's valid on read zero, from a copy where the rows
    // would be returned in place
    const bool head = mtp_on_ && plane + 1 == qsa.size();
    const auto masked = [&](const uint8_t* src) {
        if (!head || static_cast<int64_t>(row0 + rows) <= mtrk_.snap_valid) return src;
        if (src != scratch) std::memcpy(scratch, src, len);
        backend::zero_unwritten_rows(scratch, row0, rows, kv_row_, mtrk_.snap_valid);
        return static_cast<const uint8_t*>(scratch);
    };
    if (hptr && b0 >= hot) return masked(hptr + (b0 - hot));
    const size_t dev_len = std::min(len, hot - b0);
    GuardedCopy& gc = GuardedCopy::get();
    if (!gc.wait_idle({nullptr, pre_st_, pf_cs_}, backend::STREAM_IDLE_S, nullptr))
        throw backend::CopyStalled("gpu::Mega: stash stalled");
    const std::vector<GuardedCopy::Region> regions{{scratch, qsa[plane].first + b0, dev_len}};
    if (!gc.to_host(regions, [] {})) throw backend::CopyStalled("gpu::Mega: stash copy stalled");
    if (dev_len < len) std::memcpy(scratch + dev_len, hptr, len - dev_len);
    return masked(scratch);
}

size_t Mega::state_bytes() const {
    size_t b = head_tail_bytes(mtp_on_);
    for (const auto& [p, n] : state_bufs_) b += n;
    return b;
}

size_t Mega::dring_bytes() const {
    size_t b = 0;
    for (const auto& [p, n] : dring_bufs_) b += n;
    return b;
}

size_t Mega::stash_bytes() const {
    if (!snap_valid_) return 0;
    const size_t b = state_bytes() + dring_stash_bytes(snap_dring_valid_, snap_dring_ != nullptr, dring_bytes());
    const size_t kvb = (size_t)snap_pos_ * kv_row_, poolb = pool_bytes_of(h_, snap_pos_);
    return backend::snap_total_bytes(b, qsa_bufs().size() * kvb, qsa_bufs().size() * poolb);
}

bool Mega::snap_fits(const HostSnap& s) const {
    if (!backend::snap_pos_ok(s, max_ctx_) || s.state.size() != state_bytes()) return false;
    if (s.commit < 0 || s.commit > MEGA_BMAX || (s.parity != 0 && s.parity != 1)) return false;
    if (!s.dring.empty() && s.dring.size() != dring_bytes()) return false;
    const size_t nq = qsa_bufs().size();
    const size_t kvb = (size_t)s.pos * kv_row_, poolb = pool_bytes_of(h_, s.pos);
    return backend::snap_kv_pool_ok(s, nq * kvb, nq * poolb);
}

backend::SnapLayout Mega::snap_layout() const {
    const size_t nq = qsa_bufs().size();
    backend::SnapLayout out;
    if (nq > 0 && kv_row_ > 0) out.kv_plane_bytes.assign(nq, kv_row_);
    if (nq > 0 && h_.idx_dim > 0 && h_.idx_block > 0) {
        out.pool_planes = nq;
        out.pool_row_bytes = static_cast<size_t>(h_.idx_dim) * sizeof(float);
        out.pool_block = h_.idx_block;
    }
    return out;
}

// State, KV rows and indexer pool of every QSA layer from the stash into the device (or the pinned KV); false: stalled
bool Mega::restore_state(const HostSnap& s) {
    const size_t kvb = (size_t)s.pos * kv_row_, poolb = pool_bytes_of(h_, s.pos);
    const auto qsa = qsa_bufs();
    std::vector<GuardedCopy::Region> regions{
        {const_cast<uint8_t*>(s.state.data()), snap_, s.state.size() - head_tail_bytes(mtp_on_)}};
    for (size_t i = 0; i < qsa.size(); i++) {
        uint8_t* hptr = !kv_hptr_.empty() ? kv_hptr_[i] : nullptr;
        const size_t hb = hptr ? kv_vram_bytes(i, qsa.size(), s.pos) : 0;
        queue_kv_layer(regions, {const_cast<uint8_t*>(s.kv_data()) + i * kvb, qsa[i].first, hptr, kvb, hb, false});
        if (poolb) regions.push_back({const_cast<uint8_t*>(s.pool.data()) + i * poolb, qsa[i].second, poolb});
    }
    return GuardedCopy::get().to_device(regions, nullptr);  // the source is only read
}

// The source `s` stays alive until the copy has ended (the caller holds it). On a stall the slot is invalid: the
// restore point is partly overwritten, so it is dropped and CopyStalled tells the caller to compute from scratch.
void Mega::unstash(const HostSnap& s) {
    if (awaiting_commit_) throw std::runtime_error("gpu::Mega: unstash before commit");
    if (!snap_fits(s)) throw std::runtime_error("gpu::Mega: unstash with foreign sizes");
    GuardedCopy& gc = GuardedCopy::get();
    snap_valid_ = false;
    snap_dring_valid_ = false;
    if (!gc.wait_idle({nullptr, pre_st_, pf_cs_}, backend::STREAM_IDLE_S, nullptr))
        throw backend::CopyStalled("gpu::Mega: unstash stalled");
    ensure_kv_capacity(cur_slot_, s.pos);
    if (!restore_state(s)) throw backend::CopyStalled("gpu::Mega: unstash stalled");
    if (!s.dring.empty()) {
        ensure_snap_dring(s.dring.size());
        std::memcpy(snap_dring_, s.dring.data(), s.dring.size());  // load_state writes it into VRAM
        snap_dring_valid_ = true;
    }
    snap_tokens_ = s.tokens, snap_pos_ = s.pos, snap_commit_ = s.commit, snap_parity_ = s.parity;
    rope_.snap_delta = s.rope_delta;
    // The head's tracker comes from the snapshot: what it had computed and where its h is, so that rows it had not
    // computed are not taken as valid (as on CUDA). A snapshot without that part has another state size, and
    // snap_fits refuses it; the fingerprint of a file contains state_bytes(), so files of the old form are not read.
    if (mtp_on_) {
        const backend::HeadSaved saved =
            backend::get_head_saved(s.state.data() + s.state.size() - backend::kHeadSavedBytes);
        mtrk_.on_unstash_with_head(s.pos, saved.valid, saved.hlast_pos);
    } else {
        mtrk_.on_unstash(s.pos);
    }
    snap_valid_ = true;
    load_state();
    gc.prof_report("unstash");
}

// Image rows need an attention that takes M-RoPE: IMRoPE with the sections 11, 11, 10 that the kernels hard-code
// (Ornith, the Coder) or none (Bolt has no RoPE). The Coder's PLE n-grams take the image id for these rows
// (embed_tokens).
bool Mega::set_image_rows(const backend::ImageRows* rows) {
    if (rows) {
        if ((int)rows->width != (int)h_.d) return false;
        const auto ok = [](const std::array<uint32_t, 4>& s) {
            return s[0] == 11 && s[1] == 11 && s[2] == 10 && s[3] == 0;
        };
        if (m_.arch() == ArchId::Qwen35Moe) {
            if (ple_table_ || !ok(model_as<Qwen35MoeModel>(m_).hp().rope_sections)) return false;
        } else if (m_.arch() == ArchId::Qwen4Exp) {
            // The 512-expert kernels have no M-RoPE instantiation (arch/qwen4exp/kernel_512.hip)
            if (!ple_table_ || h_.n_expert > MEGA_MAX_EXPERTS || !ok(model_as<Qwen4ExpModel>(m_).hp().rope_sections))
                return false;
        } else if (m_.arch() != ArchId::NemotronHMoe) {
            return false;
        }
    }
    image_rows_ = rows;
    return true;
}

void Mega::reset() {
    HIPCHECK(hipDeviceSynchronize());
    for (const auto& [p, bytes] : state_bufs_) HIPCHECK(hipMemset(p, 0, bytes));
    for (const auto& [p, bytes] : dring_bufs_) HIPCHECK(hipMemset(p, 0, bytes));
    pos_ = 0;
    rope_.delta = 0;
    tokens_.clear();
    batch_.clear();
    pending_commit_ = 0;
    parity_ = 0;
    awaiting_commit_ = false;
    mtrk_.on_reset();
    trunk_ok_ = false;
    snap_valid_ = false;
    snap_dring_valid_ = false;
    snap_tokens_.clear();
    stats_.nan_reported = false;  // one warning per request
    shrink_slot_kv(cur_slot_);
}

}  // namespace tona::gpu
