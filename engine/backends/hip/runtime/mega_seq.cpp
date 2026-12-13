// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Several sequences side by side: canonical per-slot buffer table, lazy slot activation/deactivation, switching the
// active slot via index-based pointer rebinding, and the multi-sequence program that runs stateful steps per slot.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <format>
#include <set>
#include <stdexcept>

#include "backends/hip/kernels/mega_ops.h"
#include "backends/hip/kernels/prefill_run.h"
#include "backends/hip/runtime/mega.h"
#include "backends/hip/runtime/mega_dump.h"
#include "backends/hip/runtime/mega_util.h"
#include "base/env.h"

namespace tona::gpu {

bool Mega::in_seq(const void* p) const { return backend::find_slot_ptr(seq_bufs_, 0, p).found(); }
namespace {

size_t alloc_slot_host_buf(SeqBuf& b, int s, int64_t step_init) {
    const bool stepped = b.kind == backend::SlotBufKind::SteppedHost;
    const int64_t cells = stepped ? backend::kv_step_init(b.geo.max_cells, step_init) : 0;
    const size_t bytes = stepped ? b.geo.bytes_for_cells(cells) : b.bytes;
    void* h = nullptr;
    HIPCHECK(trace::host_malloc(&h, bytes + 64, hipHostMallocMapped | hipHostMallocNonCoherent));
    if (b.zero_init) std::memset(h, 0, bytes + 64);
    void* dptr = nullptr;
    const hipError_t e = hipHostGetDevicePointer(&dptr, h, 0);
    if (e != hipSuccess) {
        (void)trace::host_free(h);
        HIPCHECK(e);
    }
    b.host[s] = static_cast<uint8_t*>(h);
    b.dev[s] = static_cast<uint8_t*>(dptr);
    b.cur_bytes[s] = bytes;
    b.cap_cells[s] = cells;
    return bytes;
}

}  // namespace

// Copy of buffer b for slot s (s > 0): VMM VA slice (0 physical VRAM until used) for VmmDevice, initial stepped GTT
// buffer for SteppedHost, or full fixed VRAM/pinned allocation; owned by slot s (freed by free_slot_device/host).
size_t Mega::alloc_seq_buffer(SeqBuf& b, int s) {
    if (b.kind == backend::SlotBufKind::VmmDevice) {
        const int id = kv_vmm_.alloc_region(b.bytes);
        if (id >= 0) {
            b.vmm_id[s] = id;
            b.dev[s] = kv_vmm_.base(id);
            b.cur_bytes[s] = 0;
            return 0;
        }
    }
    if (b.host[0]) return alloc_slot_host_buf(b, s, kv_step_init_);
    void* p = nullptr;
    HIPCHECK(trace::dev_malloc(&p, b.bytes + 128));
    if (b.zero_init) HIPCHECK(hipMemset(p, 0, b.bytes + 128));
    b.dev[s] = static_cast<uint8_t*>(p);
    b.cur_bytes[s] = b.bytes;
    b.vmm_id[s] = -1;
    return b.bytes;
}

void Mega::alloc_slot_buffers(int s) {
    const size_t sb = state_bytes();
    size_t vram = 0, pinned = 0;
    for (SeqBuf& b : seq_bufs_) (b.host[0] ? pinned : vram) += alloc_seq_buffer(b, s);
    HIPCHECK(trace::host_malloc(reinterpret_cast<void**>(&seq_host_[s].snap), sb, hipHostMallocDefault));
    pinned += sb;
    seq_host_[s].vram_bytes = vram;
    seq_host_[s].pin_bytes = pinned;
    vram_ += vram;
    pin_bytes_ += pinned;
}

void Mega::free_slot_device(int s) noexcept {
    if (s <= 0 || s >= (int)seq_host_.size()) return;
    for (SeqBuf& b : seq_bufs_) {
        if (b.kind == backend::SlotBufKind::VmmDevice && b.vmm_id[s] >= 0) {
            (void)kv_vmm_.release_region(b.vmm_id[s]);
            b.vmm_id[s] = -1;
            b.dev[s] = nullptr;
            b.cur_bytes[s] = 0;
        } else if (!b.host[0] && b.dev[s]) {
            (void)trace::dev_free(b.dev[s]);
            b.dev[s] = nullptr;
            b.cur_bytes[s] = 0;
        }
    }
    for (void** p : {&seq_host_[s].ops, &seq_host_[s].mops, &seq_host_[s].mkops}) {
        if (*p) {
            (void)trace::dev_free(*p);
            *p = nullptr;
        }
    }
}

void Mega::free_slot_host(int s) noexcept {
    if (s <= 0 || s >= (int)seq_host_.size()) return;
    for (SeqBuf& b : seq_bufs_) {
        if (b.host[0] && b.host[s]) {
            (void)trace::host_free(b.host[s]);
            b.host[s] = nullptr;
            b.dev[s] = nullptr;
            b.cur_bytes[s] = 0;
            b.cap_cells[s] = 0;
        }
    }
    if (seq_host_[s].snap) {
        (void)trace::host_free(seq_host_[s].snap);
        seq_host_[s].snap = nullptr;
    }
}

void Mega::free_slot_storage(int s) noexcept {
    if (s <= 0 || s >= (int)seq_host_.size()) return;
    free_slot_device(s);
    free_slot_host(s);
    vram_ -= seq_host_[s].vram_bytes;
    pin_bytes_ -= seq_host_[s].pin_bytes;
    seq_host_[s] = {};
    mtp_hsrc_[s] = nullptr;
}

void Mega::alloc_mtp_seq_bufs() {
    mpick_x_ = alloc((size_t)MEGA_SMAX * 4 + MEGA_BMAX);  // per slot a pick, then NaN per route wave
    mtp_hsave_ = alloc((size_t)MEGA_SMAX * h_.n_hc * h_.d);
    HIPCHECK(trace::host_malloc(reinterpret_cast<void**>(&mpickx_host_), (MEGA_SMAX * 4 + MEGA_BMAX) * sizeof(float),
                                hipHostMallocDefault));
    pin_allocs_.push_back(mpickx_host_);
}

// Registers slot 0's state buffers in seq_bufs_. TONA_LAZY_SLOTS defaults to 1 when stepped RAM KV is enabled (16K
// initial GTT allocation cuts first slot-1 activation ~16x vs full 262K); TONA_LAZY_SLOTS=0 forces eager allocation.
void Mega::alloc_seqs() {
    for (const auto& [p, bytes] : state_bufs_) seq_buf(p, bytes, nullptr, true);
    seq_host_.assign(n_seqs_, {});
    lazy_slots_ = env::integer("TONA_LAZY_SLOTS", kv_stepped_ ? 1 : 0) != 0;
    slot_table_.init(n_seqs_, true);  // slot 0 active; further slots mark active as allocated
    kv_pool_.init(n_seqs_, backend::priority());
    if (n_seqs_ <= 1) {
        sync_kv_pool();
        return;
    }
    if (mtp_on_) alloc_mtp_seq_bufs();
    const size_t per_vram = backend::slot_init_vram_bytes(seq_bufs_);
    const size_t per_pin = backend::slot_init_pin_bytes(seq_bufs_, state_bytes());
    if (!lazy_slots_) {
        for (int s = 1; s < n_seqs_; s++) {
            alloc_slot_buffers(s);
            slot_table_.mark_active(s);
        }
        sync_kv_pool();
        // scripts/bench-decode.sh reads "pinned" from this line
        if (env::text("TONA_VRAM_LOG"))
            std::fprintf(stderr, "Sequences: %d slots, %.0f MB VRAM and %.0f MB pinned per further slot\n", n_seqs_,
                         per_vram / 1e6, per_pin / 1e6);
        return;
    }
    sync_kv_pool();
    if (env::text("TONA_VRAM_LOG"))
        std::fprintf(
            stderr,
            "Sequences: %d slots (lazy, 1 active; %.0f MB VRAM and %.0f MB pinned per further slot on demand)\n",
            n_seqs_, per_vram / 1e6, per_pin / 1e6);
}

void Mega::swap_seq(SeqHost& h) {
    std::swap(h.pos, pos_), std::swap(h.tokens, tokens_), std::swap(h.batch, batch_);
    std::swap(h.snap_tokens, snap_tokens_), std::swap(h.pending_commit, pending_commit_), std::swap(h.parity, parity_);
    std::swap(h.pass_nb, pass_nb_), std::swap(h.snap_commit, snap_commit_), std::swap(h.snap_parity, snap_parity_);
    std::swap(h.fw_m, fw_m_), std::swap(h.awaiting_commit, awaiting_commit_);
    std::swap(h.snap_valid, snap_valid_), std::swap(h.trunk_ok, trunk_ok_), std::swap(h.snap_pos, snap_pos_);
    std::swap(h.fw_pos, fw_pos_), std::swap(h.fw_row0, fw_row0_), std::swap(h.mtp, mtrk_);
    std::swap(h.rope, rope_);
    std::swap(h.snap, snap_), std::swap(h.ops, d_ops_), std::swap(h.mops, d_mops_), std::swap(h.mkops, d_mkops_);
}

template <class F>
void Mega::visit_slot_ptrs(F&& fn) {
    auto dev = [&](auto*& p) {
        if (p) fn(p, false);
    };
    for (PfLayer& layer : pf_) {
        dev(layer.dn.state), dev(layer.dn.ring), dev(layer.dn.pend_d), dev(layer.dn.pend_a), dev(layer.dn.pend_k);
        dev(layer.attn.kv), dev(layer.attn.kv_cold), dev(layer.attn.idx.raw_ring), dev(layer.attn.idx.pool);
        dev(layer.mamba.ssm), dev(layer.mamba.ring), dev(layer.mamba.pdec), dev(layer.mamba.pxdt), dev(layer.mamba.pb);
    }
    prefill_sequence(m_).retarget_state(pf_arch_, [&](float*& p) { dev(p); });
    dev(mtp_kv_), dev(mtp_pool_), dev(mtp_hlast_), dev(pf_ple_hist_);
    for (auto& [p, bytes] : state_bufs_) dev(p);
    for (uint8_t*& h : kv_hptr_)
        if (h) fn(h, true);
}

// Record the canonical (buf_idx, off, is_host) for every host-side per-slot pointer once at build time (slot 0).
void Mega::record_host_ptr_refs() {
    host_ptr_refs_.clear();
    visit_slot_ptrs([&](auto*& p, bool is_host) {
        const backend::SlotPtrRef ref =
            is_host ? backend::find_slot_host_ptr(seq_bufs_, 0, p) : backend::find_slot_dev_ptr(seq_bufs_, 0, p);
        if (!ref.found()) throw std::runtime_error("gpu::Mega: state buffer without a copy per slot");
        host_ptr_refs_.push_back(ref);
    });
}

// Retarget every host-side per-slot pointer directly to slot `to` from the canonical index table.
void Mega::retarget_slot_pointers(int to) {
    size_t idx = 0;
    visit_slot_ptrs([&](auto*& p, bool /*is_host*/) {
        if (idx >= host_ptr_refs_.size()) throw std::runtime_error("gpu::Mega: slot pointer table mismatch");
        void* q = backend::resolve_slot_ptr(seq_bufs_, host_ptr_refs_[idx++], to);
        if (!q) throw std::runtime_error("gpu::Mega: target slot buffer not allocated");
        p = static_cast<std::remove_reference_t<decltype(p)>>(q);
    });
    if (idx != host_ptr_refs_.size()) throw std::runtime_error("gpu::Mega: slot pointer count changed");
}

// A copy of a canonical program for slot s, patched via SeqPtrPatch; owned by seq_host_[s].
void* Mega::upload_slot_ops(const char* name, const std::vector<MegaOp>& ops, const std::vector<SeqPtrPatch>& patches,
                            const std::vector<std::string>& labels, int s) {
    std::vector<MegaOp> c = ops;
    backend::apply_seq_patches(c.data(), c.size(), patches, seq_bufs_, s);
    void* d = nullptr;
    HIPCHECK(trace::dev_malloc(&d, c.size() * sizeof(MegaOp)));
    HIPCHECK(hipMemcpy(d, c.data(), c.size() * sizeof(MegaOp), hipMemcpyHostToDevice));
    if (dump_) dump_->ops(std::format("slot{}.{}", s, name), c, labels);
    return d;
}

void Mega::upload_slot_programs(int s) {
    seq_host_[s].ops = upload_slot_ops("ops", ops_, sseq_patches_, labels_, s);
    if (!mtp_on_) return;
    seq_host_[s].mops = upload_slot_ops("mops", mops_, smseq_patches_, mlabels_, s);
    seq_host_[s].mkops = upload_slot_ops("mkops", mkops_, smkseq_patches_, mklabels_, s);
}

void Mega::rebind_slot_programs(int s) {
    if (xops_host_) backend::apply_seq_patches(xops_host_, xops_.size(), xseq_patches_[s], seq_bufs_, s);
    if (xmops_host_) backend::apply_seq_patches(xmops_host_, xmops_.size(), xmseq_patches_[s], seq_bufs_, s);
}

// When the elastic VRAM governor is on, cold-slot VRAM lives in evictable elastic generations; give back generations
// until allocating a slot keeps TONA_VRAM_RESERVE_MB free for the desktop.
void Mega::make_room_for_slot(size_t need_vram) {
    if (!elastic_.on() || need_vram == 0) return;
    const VramSysfs vm0 = vram_info_sysfs();
    const int64_t eff = vram_reserve_.observe({vm0.total, vm0.free, static_cast<int64_t>(vram_), elastic_.now()});
    const auto rsnap = vram_reserve_.snapshot();
    kv_pool_.set_vram_reserve_bytes(static_cast<size_t>(eff), static_cast<size_t>(rsnap.floor_bytes),
                                    static_cast<size_t>(rsnap.observed_other_bytes), rsnap.adaptive);
    if (elastic_.governing()) elastic_.governor().set_reserve(eff);
    int shrunk = 0;
    size_t freed_total = 0;
    while (elastic_.live_generations() > 0 && kv_pool_.vram_needed_for_growth(need_vram, vram_free_sysfs()) > 0) {
        prefetch_drain();
        HIPCHECK(hipDeviceSynchronize());
        const size_t freed = elastic_.shrink(cache_);
        if (freed == 0) break;
        slot_map_dirty_ = true;
        vram_ = vram_ > freed ? vram_ - freed : 0;
        if (elastic_.governing()) elastic_.governor().applied(-1);
        elastic_.count(-1);
        freed_total += freed;
        shrunk++;
    }
    kv_pool_.set_elastic(elastic_.live_generations(), elastic_steps_);
    if (shrunk > 0 && env::text("TONA_VRAM_LOG"))
        std::fprintf(stderr, "Sequences: shrank %d elastic generation(s) (%.0f MB) before slot activation\n", shrunk,
                     freed_total / 1e6);
}

void Mega::activate_slot(int s) {
    if (s < 0 || s >= n_seqs_) throw std::runtime_error(std::format("gpu::Mega: slot {} of {}", s, n_seqs_));
    if (slot_table_.is_active(s)) return;
    make_room_for_slot(backend::slot_init_vram_bytes(seq_bufs_));
    try {
        alloc_slot_buffers(s);
        upload_slot_programs(s);
        rebind_slot_programs(s);
        slot_table_.mark_active(s);
        sync_kv_pool();
    } catch (...) {
        free_slot_storage(s);
        rebind_slot_programs(s);
        sync_kv_pool();
        throw;
    }
    if (env::text("TONA_VRAM_LOG"))
        std::fprintf(stderr, "Sequences: activated slot %d (%d/%d active, +%.0f MB VRAM, +%.0f MB pinned)\n", s,
                     slot_table_.active_count(), n_seqs_, seq_host_[s].vram_bytes / 1e6, seq_host_[s].pin_bytes / 1e6);
}

bool Mega::any_awaiting_commit() const {
    if (awaiting_commit_) return true;
    for (int k = 0; k < n_seqs_; k++)
        if (k != cur_slot_ && slot_table_.is_active(k) && seq_host_[k].awaiting_commit) return true;
    return false;
}

bool Mega::deactivate_slot(int s) {
    if (!slot_table_.can_deactivate(s, any_awaiting_commit() || !pf_loans_.empty())) return false;
    prefetch_drain();
    HIPCHECK(hipDeviceSynchronize());
    if (cur_slot_ == s) use_slot(0);
    const size_t freed_vram = seq_host_[s].vram_bytes, freed_pin = seq_host_[s].pin_bytes;
    free_slot_storage(s);
    rebind_slot_programs(s);
    slot_table_.mark_cold(s);
    sync_kv_pool();
    if (env::text("TONA_VRAM_LOG"))
        std::fprintf(stderr, "Sequences: deactivated slot %d (%d/%d active, -%.0f MB VRAM, -%.0f MB pinned)\n", s,
                     slot_table_.active_count(), n_seqs_, freed_vram / 1e6, freed_pin / 1e6);
    return true;
}

void Mega::use_slot(int s) {
    if (s < 0 || s >= n_seqs_) throw std::runtime_error(std::format("gpu::Mega: slot {} of {}", s, n_seqs_));
    if (s == cur_slot_) return;
    if (!slot_table_.is_active(s)) activate_slot(s);
    const int from = cur_slot_;
    retarget_slot_pointers(s);
    swap_seq(seq_host_[from]);  // put the running values away
    swap_seq(seq_host_[s]);     // fetch those of s
    cur_slot_ = s;
}

// Step j of op `k` points at a per-slot buffer (recorded in seq_patches) or a per-token buffer (forward_multi moves it
// to the first row of the slot).
void Mega::expand_op(SeqExpand& e, size_t k, int sl) {
    const MegaOp& o = e.ops[k];
    MegaOp c = o;
    c.seq = sl;
    if (c.kind == OP_DN_CONV) c.p[12] = c.p[13] = nullptr, c.i[5] = 0;
    c.nobar = sl + 1 < n_seqs_ ? 1 : o.nobar == 2 ? 0 : o.nobar;
    if (c.kind == OP_MTP_PICK) {
        const size_t stride = mtp_pick_part_floats(kblocks_[0], kblocks_[1], kblocks_[2]);
        if (!e.ppart) e.ppart = alloc(static_cast<size_t>(MEGA_SMAX) * stride);
        c.p[2] = e.ppart + static_cast<size_t>(sl) * stride, c.p[3] = mpick_x_ + sl * 4;
    }
    if (c.kind == OP_ROUTE) c.p[1] = mpick_x_ + MEGA_SMAX * 4;
    const int out_op = (int)e.out.size();
    for (int j = 0; j < 14; j++) {
        if (!c.p[j]) continue;
        const backend::SlotPtrRef ref = backend::find_slot_dev_ptr(seq_bufs_, 0, c.p[j]);
        if (ref.found()) {
            e.seq_patches[sl].push_back({ref.off, out_op, j, ref.buf_idx});
            c.p[j] = backend::resolve_slot_ptr(seq_bufs_, ref, sl);
        } else if (const int64_t r = row_bytes_at(c.p[j])) {
            e.patches.push_back({static_cast<uint8_t*>(c.p[j]), r, out_op, j, sl});
        }
    }
    e.out.push_back(c), e.out_labels.push_back(std::format("{}#{}", e.labels[k], sl));
}

void Mega::expand_program(SeqExpand& e) {
    for (size_t k = 0; k < e.ops.size(); k++) {
        const MegaOp& o = e.ops[k];
        if (e.per_slot.contains(o.kind)) {
            for (int sl = 0; sl < n_seqs_; sl++) expand_op(e, k, sl);
            continue;
        }
        for (const void* q : o.p)
            if (in_seq(q))
                throw std::runtime_error(
                    std::format("gpu::Mega: step {} reads sequence state but does not run per slot", e.labels[k]));
        MegaOp c = o;
        if (c.nobar == 2) c.nobar = 0;
        e.out.push_back(c), e.out_labels.push_back(e.labels[k]);
    }
}

// Pinned host copy of an expanded program (forward_multi patches the row pointers there) and its device buffer
void Mega::publish_x_program(const std::vector<MegaOp>& ops, MegaOp*& host, void*& dev) {
    HIPCHECK(trace::host_malloc(reinterpret_cast<void**>(&host), ops.size() * sizeof(MegaOp), hipHostMallocDefault));
    pin_allocs_.push_back(host);
    std::memcpy(host, ops.data(), ops.size() * sizeof(MegaOp));
    HIPCHECK(trace::dev_malloc(&dev, ops.size() * sizeof(MegaOp)));
    allocs_.push_back(dev);
}

// Canonical patch tables and multi-sequence programs built once from slot 0's templates. Per-slot device programs for
// eager slots (default) are uploaded here; Cold slots (TONA_LAZY_SLOTS=1) upload and rebind on demand in
// activate_slot().
void Mega::build_seq_progs() {
    const bool has_dyn = std::any_of(seq_bufs_.begin(), seq_bufs_.end(),
                                     [](const SeqBuf& b) { return b.kind != backend::SlotBufKind::Fixed; });
    if (n_seqs_ <= 1 && !has_dyn) return;
    for (const auto* tasks : {&tasks_, &mtasks_})
        for (const MegaTask& t : *tasks)
            if (in_seq(t.t.x) || in_seq(t.t.y) || in_seq(t.t.xq.q) || in_seq(t.t.xq.meta))
                throw std::runtime_error("gpu::Mega: matvec task reads or writes the state of a sequence");
    sseq_patches_ = backend::record_op_patches(ops_, seq_bufs_);
    if (mtp_on_) {
        smseq_patches_ = backend::record_op_patches(mops_, seq_bufs_);
        smkseq_patches_ = backend::record_op_patches(mkops_, seq_bufs_);
    }
    record_host_ptr_refs();
    if (n_seqs_ <= 1) return;
    for (int s = 1; s < n_seqs_; s++)
        if (slot_table_.is_active(s)) upload_slot_programs(s);
    static const std::set<int> stateful = {OP_DN_CONV,
                                           OP_DN_RECUR,
                                           OP_QSA_PREP,
                                           OP_IDX_SCORE,
                                           OP_TOPK,
                                           OP_ATTN,
                                           OP_ATTN_SPLIT,
                                           OP_ATTN_WMMA,
                                           OP_ATTN_MERGE,
                                           OP_PLE_CONV,
                                           OP_FATTN_PREP,
                                           OP_FATTN_SPLIT,
                                           OP_FATTN_MERGE,
                                           OP_MAMBA_CONV,
                                           OP_MAMBA_SCAN,
                                           OP_KOLIBRI_SLIDING_PREP,
                                           OP_KOLIBRI_SLIDING_ATTN,
                                           OP_KOLIBRI_SPARSE_PREP,
                                           OP_KOLIBRI_POOL_SCORE,
                                           OP_KOLIBRI_POOL_SELECT,
                                           OP_KOLIBRI_SPARSE_SCORE,
                                           OP_KOLIBRI_SPARSE_SELECT,
                                           OP_KOLIBRI_SPARSE_ATTN,
                                           OP_KOLIBRI_ATTN_MERGE};
    SeqExpand target{ops_, labels_, stateful, xops_, xlabels_, xpatch_, xseq_patches_};
    expand_program(target);
    publish_x_program(xops_, xops_host_, d_xops_);
    if (!mtp_on_) return;
    // MTP head: QSA with its own KV per slot, the pick (two phases) per slot with its own partial and result buffers
    static const std::set<int> mtp_stateful = {OP_QSA_PREP,   OP_IDX_SCORE,   OP_TOPK,       OP_ATTN,
                                               OP_ATTN_SPLIT, OP_ATTN_WMMA,   OP_ATTN_MERGE, OP_MTP_PICK,
                                               OP_FATTN_PREP, OP_FATTN_SPLIT, OP_FATTN_MERGE};
    SeqExpand head{mops_, mlabels_, mtp_stateful, xmops_, xmlabels_, xmpatch_, xmseq_patches_};
    expand_program(head);
    publish_x_program(xmops_, xmops_host_, d_xmops_);
}

}  // namespace tona::gpu
