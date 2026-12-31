// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Dynamic per-slot KV memory (Stage 2b, #32):
// - Stepped GTT-backed RAM KV (16K -> 32K -> 64K -> 128K -> 256K): grows geometrically on demand, copies only the
//   active prefix [0..live_pos), and repatches all MegaOp and host pointers via canonical SeqPtrPatch.
// - Chunked HIP VMM VRAM KV and QSA indexer pools: commits 2 MiB physical chunks monotonically at the tail with zero
//   pointer changes and releases physical chunks on deactivate_slot() or reset() without ever remapping a dead VA.
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "backends/hip/runtime/mega.h"
#include "backends/hip/runtime/mega_util.h"
#include "base/env.h"
#include "core/memory/host_leave.h"

namespace tona::gpu {

namespace {

constexpr unsigned kShortVram = 1, kShortHost = 2;  // bits of Mega::kv_short_

// Upload a patched copy of a canonical op template into an already-allocated device ops buffer.
void upload_repatched(void* dst, const std::vector<MegaOp>& tmpl, const std::vector<SeqPtrPatch>& patches,
                      const std::vector<SeqBuf>& bufs, int s) {
    if (!dst || patches.empty()) return;
    std::vector<MegaOp> c = tmpl;
    backend::apply_seq_patches(c.data(), c.size(), patches, bufs, s);
    HIPCHECK(hipMemcpy(dst, c.data(), c.size() * sizeof(MegaOp), hipMemcpyHostToDevice));
}

// Allocate a GTT-backed pinned host buffer and fetch its device pointer, freeing on error.
void alloc_gtt_kv(size_t bytes, uint8_t*& host_out, uint8_t*& dev_out) {
    void* h = nullptr;
    HIPCHECK(trace::host_malloc(&h, bytes + 64, hipHostMallocMapped | hipHostMallocNonCoherent));
    void* d = nullptr;
    const hipError_t e = hipHostGetDevicePointer(&d, h, 0);
    if (e != hipSuccess) {
        (void)trace::host_free(h);
        HIPCHECK(e);
    }
    host_out = static_cast<uint8_t*>(h);
    dev_out = static_cast<uint8_t*>(d);
}

// Grow one SteppedHost buffer of slot s to at least need_cells, copying [0..live_pos). Returns delta pinned bytes.
size_t grow_one_stepped_host(SeqBuf& b, int s, int64_t need_cells, int64_t live_pos, int64_t step_init) {
    const int64_t new_cells = backend::kv_next_step(b.cap_cells[s], need_cells, b.geo.max_cells, step_init);
    const size_t new_bytes = b.geo.bytes_for_cells(new_cells);
    const size_t old_bytes = b.cur_bytes[s];
    if (new_bytes <= old_bytes) return 0;
    uint8_t* new_h = nullptr;
    uint8_t* new_d = nullptr;
    alloc_gtt_kv(new_bytes, new_h, new_d);
    backend::kv_copy_prefix(new_h, b.host[s], b.geo, live_pos, b.cap_cells[s]);
    (void)trace::host_free(b.host[s]);
    b.host[s] = new_h;
    b.dev[s] = new_d;
    b.cur_bytes[s] = new_bytes;
    b.cap_cells[s] = new_cells;
    return new_bytes - old_bytes;
}

// Shrink one SteppedHost buffer of slot s back to its initial step size. Returns freed pinned bytes.
size_t shrink_one_stepped_host(SeqBuf& b, int s, int64_t step_init) {
    const int64_t init_cells = backend::kv_step_init(b.geo.max_cells, step_init);
    const size_t init_bytes = b.geo.bytes_for_cells(init_cells);
    if (b.cur_bytes[s] <= init_bytes) return 0;
    uint8_t* new_h = nullptr;
    uint8_t* new_d = nullptr;
    alloc_gtt_kv(init_bytes, new_h, new_d);
    const size_t freed = b.cur_bytes[s] - init_bytes;
    (void)trace::host_free(b.host[s]);
    b.host[s] = new_h;
    b.dev[s] = new_d;
    b.cur_bytes[s] = init_bytes;
    b.cap_cells[s] = init_cells;
    return freed;
}

struct GrowthPlan {
    bool need_host = false;
    size_t vmm_need = 0;
};

GrowthPlan scan_growth(const std::vector<SeqBuf>& bufs, const KvVmmArena& vmm, int s, int64_t needed_pos) {
    GrowthPlan p;
    for (const SeqBuf& b : bufs) {
        if (b.kind == backend::SlotBufKind::SteppedHost) {
            if (b.geo.cells_for_pos(needed_pos) > b.cap_cells[s]) p.need_host = true;
        } else if (b.kind == backend::SlotBufKind::VmmDevice && b.vmm_id[s] >= 0) {
            p.vmm_need += vmm.pending_commit_bytes(b.vmm_id[s], b.geo.bytes_for_cells(b.geo.cells_for_pos(needed_pos)));
        }
    }
    return p;
}

size_t commit_vmm_slot(std::vector<SeqBuf>& bufs, KvVmmArena& vmm, int s, int64_t needed_pos, size_t& vram_total,
                       SeqHost& host) {
    size_t added = 0;
    for (SeqBuf& b : bufs) {
        if (b.kind != backend::SlotBufKind::VmmDevice || b.vmm_id[s] < 0) continue;
        const size_t req = b.geo.bytes_for_cells(b.geo.cells_for_pos(needed_pos));
        const size_t delta = vmm.ensure_committed(b.vmm_id[s], req);
        if (delta == 0) continue;
        b.cur_bytes[s] = vmm.committed(b.vmm_id[s]);
        vram_total += delta;
        if (s > 0) host.vram_bytes += delta;
        added += delta;
    }
    return added;
}

struct HostGrowReq {
    int s;
    int64_t needed_pos, live, step_init;
};

size_t grow_host_slot(std::vector<SeqBuf>& bufs, const HostGrowReq& req, size_t& pin_total, SeqHost& host,
                      bool& grew_any) {
    size_t added = 0;
    for (SeqBuf& b : bufs) {
        if (b.kind != backend::SlotBufKind::SteppedHost) continue;
        const int64_t need_cells = b.geo.cells_for_pos(req.needed_pos);
        if (need_cells <= b.cap_cells[req.s]) continue;
        const size_t delta = grow_one_stepped_host(b, req.s, need_cells, req.live, req.step_init);
        grew_any = true;
        if (req.s > 0) {
            pin_total += delta;
            host.pin_bytes += delta;
        }
        added += delta;
    }
    return added;
}

struct ShrinkPlan {
    bool host_grown = false;
    bool shrink_vmm = false;
};

ShrinkPlan scan_shrink(const std::vector<SeqBuf>& bufs, const KvVmmArena& vmm, int s) {
    ShrinkPlan p;
    bool vmm_grown = false;
    size_t vmm_slot_va = 0;
    for (const SeqBuf& b : bufs) {
        if (b.kind == backend::SlotBufKind::SteppedHost && b.cur_bytes[s] > b.initial_bytes()) p.host_grown = true;
        if (b.kind == backend::SlotBufKind::VmmDevice && b.vmm_id[s] >= 0) {
            vmm_slot_va += vmm.reserved(b.vmm_id[s]);
            if (b.cur_bytes[s] > b.initial_bytes()) vmm_grown = true;
        }
    }
    p.shrink_vmm = vmm_grown && vmm.va_remaining() >= 4 * vmm_slot_va;
    return p;
}

size_t shrink_host_slot(std::vector<SeqBuf>& bufs, int s, int64_t step_init, size_t& pin_total, SeqHost& host,
                        bool& shrunk_any) {
    size_t freed = 0;
    for (SeqBuf& b : bufs) {
        if (b.kind != backend::SlotBufKind::SteppedHost || b.cur_bytes[s] <= b.initial_bytes()) continue;
        const size_t delta = shrink_one_stepped_host(b, s, step_init);
        if (delta == 0) continue;
        shrunk_any = true;
        if (s > 0) {
            pin_total = pin_total > delta ? pin_total - delta : 0;
            host.pin_bytes = host.pin_bytes > delta ? host.pin_bytes - delta : 0;
        }
        freed += delta;
    }
    return freed;
}

size_t shrink_vmm_slot(std::vector<SeqBuf>& bufs, KvVmmArena& vmm, int s, size_t& vram_total, SeqHost& host,
                       bool& shrunk_any) {
    size_t freed = 0;
    for (SeqBuf& b : bufs) {
        if (b.kind != backend::SlotBufKind::VmmDevice || b.vmm_id[s] < 0 || b.cur_bytes[s] == 0) continue;
        const int new_id = vmm.alloc_region(b.bytes);
        if (new_id < 0) continue;
        const size_t delta = vmm.release_region(b.vmm_id[s]);
        b.vmm_id[s] = new_id;
        b.dev[s] = vmm.base(new_id);
        b.cur_bytes[s] = 0;
        shrunk_any = true;
        vram_total = vram_total > delta ? vram_total - delta : 0;
        if (s > 0) host.vram_bytes = host.vram_bytes > delta ? host.vram_bytes - delta : 0;
        freed += delta;
    }
    return freed;
}

int64_t live_pos_of(const SeqHost& h, const backend::KvLivePosInput& cur, bool is_cur) {
    if (is_cur) return backend::live_kv_pos(cur);
    return backend::live_kv_pos({h.pos, h.snap_pos, h.snap_valid, cur.mtp_active, h.mtp.pos, h.mtp.nb});
}

// The bytes the buffers of slot `s` would add to hold `positions`, in VRAM and in pinned RAM, from what the slot holds
// (nothing for a cold slot) and by the steps ensure_kv_capacity takes
struct KvNeed {
    size_t vram = 0, host = 0;
};

KvNeed kv_need_of(const std::vector<SeqBuf>& bufs, int s, bool active, int64_t positions, int64_t step_init) {
    KvNeed n;
    for (const SeqBuf& b : bufs) {
        const int64_t want = b.geo.cells_for_pos(positions);
        if (b.kind == backend::SlotBufKind::VmmDevice) {
            const size_t held = active ? b.cur_bytes[s] : 0, full = b.geo.bytes_for_cells(want);
            n.vram += full > held ? full - held : 0;
        } else if (b.kind == backend::SlotBufKind::SteppedHost) {
            const int64_t cap = active ? b.cap_cells[s] : 0;
            const size_t next = b.geo.bytes_for_cells(backend::kv_next_step(cap, want, b.geo.max_cells, step_init));
            const size_t held = active ? b.cur_bytes[s] : 0;
            n.host += next > held ? next - held : 0;
        } else if (!active) {  // a fixed buffer is allocated whole when the slot starts
            (b.host[0] ? n.host : n.vram) += b.bytes;
        }
    }
    return n;
}

}  // namespace

void Mega::init_kv_dynamic() {
    kv_stepped_ = env::integer("TONA_KV_STEPPED", 1) != 0;
    kv_step_init_ = env::integer("TONA_KV_STEP_INIT", backend::kDefaultKvStepInit);
    if (kv_step_init_ <= 0) kv_stepped_ = false;
    (void)kv_vmm_.open();
}

void Mega::repatch_slot(int s) {
    if (s < 0 || s >= n_seqs_) return;
    const bool cur = (s == cur_slot_);
    upload_repatched(cur ? d_ops_ : seq_host_[s].ops, ops_, sseq_patches_, seq_bufs_, s);
    if (mtp_on_) {
        upload_repatched(cur ? d_mops_ : seq_host_[s].mops, mops_, smseq_patches_, seq_bufs_, s);
        upload_repatched(cur ? d_mkops_ : seq_host_[s].mkops, mkops_, smkseq_patches_, seq_bufs_, s);
    }
    if (n_seqs_ > 1) rebind_slot_programs(s);
    if (cur) retarget_slot_pointers(cur_slot_);
}

void Mega::ensure_kv_capacity(int s, int64_t needed_pos) {
    if (needed_pos <= 0 || !slot_table_.is_active(s)) return;
    const GrowthPlan plan = scan_growth(seq_bufs_, kv_vmm_, s, needed_pos);
    if (!plan.need_host && plan.vmm_need == 0) return;

    size_t vmm_added = 0;
    size_t host_added = 0;
    bool host_grew = false;
    try {
        if (plan.vmm_need > 0) {
            make_room_for_slot(plan.vmm_need);
            vmm_added = commit_vmm_slot(seq_bufs_, kv_vmm_, s, needed_pos, vram_, seq_host_[s]);
        }
        if (plan.need_host) {
            prefetch_drain();
            HIPCHECK(hipDeviceSynchronize());
            const backend::KvLivePosInput cur_in{pos_, snap_pos_, snap_valid_, mtp_on_, mtrk_.pos, mtrk_.nb};
            const HostGrowReq req{s, needed_pos, live_pos_of(seq_host_[s], cur_in, s == cur_slot_), kv_step_init_};
            host_added = grow_host_slot(seq_bufs_, req, pin_bytes_, seq_host_[s], host_grew);
            if (host_grew) repatch_slot(s);
        }
    } catch (...) {
        if (host_grew) repatch_slot(s);
        sync_kv_pool();
        throw;
    }

    if ((vmm_added > 0 || host_added > 0) && env::text("TONA_VRAM_LOG"))
        std::fprintf(stderr, "KV dynamic: slot %d grew for pos %lld (+%.1f MB VRAM VMM, +%.1f MB pinned GTT)\n", s,
                     (long long)needed_pos, vmm_added / 1e6, host_added / 1e6);
    sync_kv_pool();
}

bool Mega::kv_reserve(int64_t positions) {
    const int s = cur_slot_;
    const auto fits = [&] {
        const GrowthPlan plan = scan_growth(seq_bufs_, kv_vmm_, s, positions);
        return !plan.need_host && plan.vmm_need == 0;
    };
    const bool ok = backend::kv_try_reserve(fits, [&] { ensure_kv_capacity(s, positions); });
    if (!ok) {
        const GrowthPlan plan = scan_growth(seq_bufs_, kv_vmm_, s, positions);
        kv_short_ = (plan.vmm_need > 0 ? kShortVram : 0) | (plan.need_host ? kShortHost : 0);
    }
    return ok;
}

// Per other active slot, what leaving would give back of the memory that ran short: a deactivated slot gives all it
// holds, slot 0 (never deactivated, only reset) the pinned bytes above its first step and its VRAM only where the reset
// shrinks it (scan_shrink). A slot that gives nothing back is never named, so dropping it cannot go on forever.
int Mega::kv_blocker() const {
    std::vector<size_t> back(static_cast<size_t>(n_seqs_), 0);
    for (int s = 0; s < n_seqs_; s++) {
        if (s == cur_slot_ || !slot_table_.is_active(s)) continue;
        const bool reset_only = s == 0, vram_shrinks = !reset_only || scan_shrink(seq_bufs_, kv_vmm_, s).shrink_vmm;
        for (const SeqBuf& b : seq_bufs_) {
            if (b.kind == backend::SlotBufKind::VmmDevice && (kv_short_ & kShortVram) && vram_shrinks)
                back[static_cast<size_t>(s)] += b.cur_bytes[s];
            if (b.kind == backend::SlotBufKind::SteppedHost && (kv_short_ & kShortHost))
                back[static_cast<size_t>(s)] +=
                    reset_only ? b.cur_bytes[s] - std::min(b.cur_bytes[s], b.initial_bytes()) : b.cur_bytes[s];
        }
    }
    return backend::kv_blocker_slot(back, cur_slot_);
}

// Room for `positions` on slot s without changing anything: the VRAM the growth commits stays above the headroom (what
// the elastic experts could give back is not counted, so a parked chat may wait a little longer than needed) and the
// pinned RAM stays inside what the machine leaves (core/memory/host_leave.h)
bool Mega::kv_fits(int s, int64_t positions) const {
    if (s < 0 || s >= n_seqs_) return true;
    const bool active = slot_table_.is_active(s);
    KvNeed n = kv_need_of(seq_bufs_, s, active, std::min(positions, max_ctx_), kv_step_init_);
    if (!active) n.host += state_bytes();  // the pinned snapshot of the slot (alloc_slot_buffers)
    if (kv_pool_.vram_needed_for_growth(n.vram, vram_free_sysfs()) > 0) return false;
    return n.host == 0 || static_cast<int64_t>(n.host) <= backend::host_room_now(backend::free_ram_bytes()).leave_floor;
}

void Mega::shrink_slot_kv(int s) {
    if (!slot_table_.is_active(s)) return;
    const ShrinkPlan plan = scan_shrink(seq_bufs_, kv_vmm_, s);
    if (!plan.host_grown && !plan.shrink_vmm) return;

    size_t freed_pin = 0;
    size_t freed_vram = 0;
    bool shrunk_any = false;
    try {
        if (plan.host_grown)
            freed_pin = shrink_host_slot(seq_bufs_, s, kv_step_init_, pin_bytes_, seq_host_[s], shrunk_any);
        if (plan.shrink_vmm) freed_vram = shrink_vmm_slot(seq_bufs_, kv_vmm_, s, vram_, seq_host_[s], shrunk_any);
    } catch (...) {
        if (shrunk_any) {
            (s == cur_slot_ ? snap_valid_ : seq_host_[s].snap_valid) = false;
            repatch_slot(s);
        }
        sync_kv_pool();
        throw;
    }
    if (!shrunk_any) return;
    (s == cur_slot_ ? snap_valid_ : seq_host_[s].snap_valid) = false;
    repatch_slot(s);
    sync_kv_pool();
    if (env::text("TONA_VRAM_LOG"))
        std::fprintf(stderr, "KV dynamic: slot %d shrank on reset (-%.1f MB VRAM VMM, -%.1f MB pinned GTT)\n", s,
                     freed_vram / 1e6, freed_pin / 1e6);
}

void Mega::free_slot0_dynamic_host() noexcept {
    for (SeqBuf& b : seq_bufs_) {
        if (b.kind == backend::SlotBufKind::SteppedHost && b.host[0]) {
            (void)trace::host_free(b.host[0]);
            b.host[0] = nullptr;
            b.dev[0] = nullptr;
        }
    }
}

void Mega::sync_kv_pool() {
    size_t vmm_res = 0;
    for (int s = 0; s < n_seqs_; s++) {
        const bool active = slot_table_.is_active(s);
        size_t vram_kv = 0, gtt_kv = 0;
        if (active) {
            for (const SeqBuf& b : seq_bufs_) {
                if (b.kind == backend::SlotBufKind::VmmDevice) {
                    vram_kv += b.cur_bytes[s];
                    if (b.vmm_id[s] >= 0) vmm_res += kv_vmm_.reserved(b.vmm_id[s]);
                } else if (b.kind == backend::SlotBufKind::SteppedHost) {
                    gtt_kv += b.cur_bytes[s];
                } else if (b.geo.active()) {
                    (b.host[0] ? gtt_kv : vram_kv) += b.cur_bytes[s];
                }
            }
        }
        kv_pool_.set_slot_state(s, active, vram_kv, gtt_kv);
    }
    kv_pool_.set_vram_reserved(vmm_res);
    kv_pool_.set_elastic(elastic_.live_generations(), elastic_steps_);
}

backend::KvPoolStats Mega::kv_pool_stats() const { return kv_pool_.snapshot(); }
}  // namespace tona::gpu
