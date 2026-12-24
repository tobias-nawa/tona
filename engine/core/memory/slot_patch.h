// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Canonical per-slot buffer table, pointer-patch records (SeqPtrPatch), and lazy slot activation state.
// Replaces runtime pointer-range translation with index-based patching from slot 0's canonical templates,
// so slots 1..n_seqs-1 can start Cold (unallocated) and be activated or deactivated on demand.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <vector>

#include "core/backend_types.h"
#include "core/memory/kv_dynamic.h"

namespace tona::backend {

enum class SlotBufKind : uint8_t { Fixed, SteppedHost, VmmDevice };

// One per-slot buffer registered at build time: slot 0 is always present; slots 1..SMAX-1 are allocated lazily and
// null while Cold. host[s] is non-null when the buffer lives in mapped pinned host memory.
struct SlotBuf {
    uint8_t* dev[SMAX] = {};
    uint8_t* host[SMAX] = {};
    size_t bytes = 0;                     // full max_ctx size in bytes
    size_t init_bytes = 0;                // initial allocation bytes on activation (0 => bytes)
    size_t cur_bytes[SMAX] = {};          // currently allocated/committed bytes per slot (0 => bytes if Fixed)
    int64_t cap_cells[SMAX] = {};         // current cell capacity per slot (SteppedHost)
    int vmm_id[SMAX] = {-1, -1, -1, -1};  // VMM region handle per slot (-1: none)
    KvBufGeo geo;                         // cell geometry for dynamic KV/pool buffers
    SlotBufKind kind = SlotBufKind::Fixed;
    bool zero_init = false;  // true for small recurrent/conv state; false for KV/pool written before read

    size_t initial_bytes() const { return init_bytes > 0 ? init_bytes : bytes; }
    size_t span_bytes(int s) const {
        if (s < 0 || s >= SMAX) return 0;
        return kind == SlotBufKind::SteppedHost && cur_bytes[s] > 0 ? cur_bytes[s] : bytes;
    }
    size_t active_bytes(int s) const {
        if (s < 0 || s >= SMAX || !dev[s]) return 0;
        if (kind == SlotBufKind::Fixed) return cur_bytes[s] > 0 ? cur_bytes[s] : bytes;
        return cur_bytes[s];
    }
};

// Resolved index and byte offset into a SlotBuf table.
struct SlotPtrRef {
    size_t off = 0;
    int buf_idx = -1;
    bool is_host = false;
    bool found() const { return buf_idx >= 0; }
};

// Canonical patch entry for one pointer argument of one program op: ops[op].p[arg] = bufs[buf_idx].dev[slot] + off.
struct SeqPtrPatch {
    size_t off = 0;
    int op = 0;
    int arg = 0;
    int buf_idx = -1;
};

inline SlotPtrRef find_slot_dev_ptr(const std::vector<SlotBuf>& bufs, int slot, const void* p) {
    if (!p || slot < 0 || slot >= SMAX) return {};
    const auto a = reinterpret_cast<uintptr_t>(p);
    for (size_t i = 0; i < bufs.size(); i++) {
        const uint8_t* base = bufs[i].dev[slot];
        if (!base) continue;
        const auto b = reinterpret_cast<uintptr_t>(base);
        if (a >= b && a - b < bufs[i].span_bytes(slot)) return {(size_t)(a - b), (int)i, false};
    }
    return {};
}

inline SlotPtrRef find_slot_host_ptr(const std::vector<SlotBuf>& bufs, int slot, const void* p) {
    if (!p || slot < 0 || slot >= SMAX) return {};
    const auto a = reinterpret_cast<uintptr_t>(p);
    for (size_t i = 0; i < bufs.size(); i++) {
        const uint8_t* base = bufs[i].host[slot];
        if (!base) continue;
        const auto b = reinterpret_cast<uintptr_t>(base);
        if (a >= b && a - b < bufs[i].span_bytes(slot)) return {(size_t)(a - b), (int)i, true};
    }
    return {};
}

inline SlotPtrRef find_slot_ptr(const std::vector<SlotBuf>& bufs, int slot, const void* p) {
    const SlotPtrRef dev = find_slot_dev_ptr(bufs, slot, p);
    return dev.found() ? dev : find_slot_host_ptr(bufs, slot, p);
}

inline void* resolve_slot_ptr(const std::vector<SlotBuf>& bufs, const SlotPtrRef& ref, int slot) {
    if (!ref.found() || slot < 0 || slot >= SMAX || (size_t)ref.buf_idx >= bufs.size()) return nullptr;
    uint8_t* base = ref.is_host ? bufs[ref.buf_idx].host[slot] : bufs[ref.buf_idx].dev[slot];
    return base ? base + ref.off : nullptr;
}

// Record all op.p[j] pointers in a slot-0 template program that target any buffer in `bufs`.
template <class Op>
std::vector<SeqPtrPatch> record_op_patches(const std::vector<Op>& ops, const std::vector<SlotBuf>& bufs) {
    std::vector<SeqPtrPatch> out;
    for (size_t k = 0; k < ops.size(); k++) {
        const int n_ptrs = (int)std::size(ops[k].p);
        for (int j = 0; j < n_ptrs; j++) {
            const SlotPtrRef ref = find_slot_dev_ptr(bufs, 0, ops[k].p[j]);
            if (ref.found()) out.push_back({ref.off, (int)k, j, ref.buf_idx});
        }
    }
    return out;
}

// Rebind patched pointers in `ops[0..n_ops)` to `slot`'s buffer addresses (nullptr when `slot` is Cold).
template <class Op>
void apply_seq_patches(Op* ops, size_t n_ops, const std::vector<SeqPtrPatch>& patches, const std::vector<SlotBuf>& bufs,
                       int slot) {
    if (!ops || slot < 0 || slot >= SMAX) return;
    const int n_ptrs = (int)std::size(ops[0].p);
    for (const SeqPtrPatch& pt : patches) {
        if (pt.op < 0 || (size_t)pt.op >= n_ops || pt.arg < 0 || pt.arg >= n_ptrs) continue;
        if (pt.buf_idx < 0 || (size_t)pt.buf_idx >= bufs.size()) continue;
        uint8_t* base = bufs[pt.buf_idx].dev[slot];
        ops[pt.op].p[pt.arg] = base ? base + pt.off : nullptr;
    }
}

// Tracks which sequence slots (0..n_seqs-1) currently have allocated storage. Slot 0 is always active.
class SlotTable {
public:
    void init(int n_seqs, bool lazy) {
        n_seqs_ = n_seqs < 1 ? 1 : (n_seqs > SMAX ? SMAX : n_seqs);
        for (int s = 0; s < SMAX; s++) active_[s].store((s == 0) || (!lazy && s < n_seqs_), std::memory_order_relaxed);
    }

    int seqs() const { return n_seqs_; }
    bool is_active(int s) const {
        return s >= 0 && s < n_seqs_ && s < SMAX && active_[s].load(std::memory_order_relaxed);
    }

    int active_count() const {
        int n = 0;
        for (int s = 0; s < n_seqs_ && s < SMAX; s++) n += active_[s].load(std::memory_order_relaxed) ? 1 : 0;
        return n;
    }

    bool can_activate(int s) const {
        return s > 0 && s < n_seqs_ && s < SMAX && !active_[s].load(std::memory_order_relaxed);
    }
    bool can_deactivate(int s, bool busy) const {
        return s > 0 && s < n_seqs_ && s < SMAX && active_[s].load(std::memory_order_relaxed) && !busy;
    }

    void mark_active(int s) {
        if (s >= 0 && s < n_seqs_ && s < SMAX) active_[s].store(true, std::memory_order_relaxed);
    }

    void mark_cold(int s) {
        if (s > 0 && s < n_seqs_ && s < SMAX) active_[s].store(false, std::memory_order_relaxed);
    }

private:
    int n_seqs_ = 1;
    // written by the engine thread, read by /status (kv_pool_stats) on the HTTP threads: relaxed atomics, no ordering
    // is needed for a count of slots
    std::atomic<bool> active_[SMAX] = {true};
};

// VRAM bytes owned by one full-context sequence slot (device-only buffers; pinned host buffers have host[0] !=
// nullptr).
inline size_t slot_vram_bytes(const std::vector<SlotBuf>& bufs) {
    size_t bytes = 0;
    for (const SlotBuf& b : bufs)
        if (!b.host[0]) bytes += b.bytes;
    return bytes;
}

// Initial VRAM bytes committed when activating a slot (VmmDevice buffers start at 0 physical VRAM until used).
inline size_t slot_init_vram_bytes(const std::vector<SlotBuf>& bufs) {
    size_t bytes = 0;
    for (const SlotBuf& b : bufs)
        if (!b.host[0] && b.kind != SlotBufKind::VmmDevice) bytes += b.initial_bytes();
    return bytes;
}

// VRAM bytes that slots currently Cold commit when they start: their state and first steps, not their full ceiling.
inline size_t cold_slot_vram_bytes(const std::vector<SlotBuf>& bufs, const SlotTable& table) {
    const int cold = table.seqs() - table.active_count();
    return cold > 0 ? (size_t)cold * slot_init_vram_bytes(bufs) : 0;
}

// VRAM the plan keeps out of the immovable expert slots: the first conversation's uncommitted growth up to the full
// context, plus what each further conversation commits when it starts. Those grow later out of the free memory and
// take turns when it is gone (core/memory/seq_kv_terms.h), so a second conversation costs no expert slots.
inline size_t deferred_vram_bytes(const std::vector<SlotBuf>& bufs, const SlotTable& table) {
    size_t bytes = cold_slot_vram_bytes(bufs, table);
    for (const SlotBuf& b : bufs) {
        if (b.host[0] || !table.is_active(0)) continue;
        const size_t cur = b.active_bytes(0);
        if (b.bytes > cur) bytes += b.bytes - cur;
    }
    return bytes;
}

// Pinned host bytes owned by one full-context sequence slot (mapped host buffers plus the pinned restore point).
inline size_t slot_pin_bytes(const std::vector<SlotBuf>& bufs, size_t state_bytes) {
    size_t bytes = state_bytes;
    for (const SlotBuf& b : bufs)
        if (b.host[0]) bytes += b.bytes;
    return bytes;
}

// Initial pinned host bytes allocated when activating a slot (stepped RAM KV uses its initial step size).
inline size_t slot_init_pin_bytes(const std::vector<SlotBuf>& bufs, size_t state_bytes) {
    size_t bytes = state_bytes;
    for (const SlotBuf& b : bufs)
        if (b.host[0]) bytes += b.initial_bytes();
    return bytes;
}

// Initial pinned host bytes deferred by slots that are currently Cold (uses stepped initial size when stepped).
inline size_t cold_slot_pin_bytes(const std::vector<SlotBuf>& bufs, const SlotTable& table, size_t state_bytes) {
    const int cold = table.seqs() - table.active_count();
    return cold > 0 ? (size_t)cold * slot_init_pin_bytes(bufs, state_bytes) : 0;
}

// Total remaining GTT headroom needed if every slot grows to max_ctx (active slots' stepped headroom plus cold slots'
// full ceiling). Reserved from GTT in pin_experts() so stepped RAM KV never falls back to userptr.
inline size_t deferred_pin_bytes(const std::vector<SlotBuf>& bufs, const SlotTable& table, size_t state_bytes) {
    const int cold = table.seqs() - table.active_count();
    size_t bytes = cold > 0 ? (size_t)cold * slot_pin_bytes(bufs, state_bytes) : 0;
    for (int s = 0; s < table.seqs() && s < SMAX; s++) {
        if (!table.is_active(s)) continue;
        for (const SlotBuf& b : bufs) {
            if (!b.host[0]) continue;
            const size_t cur = b.active_bytes(s);
            if (b.bytes > cur) bytes += b.bytes - cur;
        }
    }
    return bytes;
}

}  // namespace tona::backend
