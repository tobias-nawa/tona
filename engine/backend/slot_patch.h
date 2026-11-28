// Canonical per-slot buffer table, pointer-patch records (SeqPtrPatch), and lazy slot activation state.
// Replaces runtime pointer-range translation with index-based patching from slot 0's canonical templates,
// so slots 1..n_seqs-1 can start Cold (unallocated) and be activated or deactivated on demand.
#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <vector>

#include "backend/backend.h"

namespace tona::backend {

// One per-slot buffer registered at build time: slot 0 is always present; slots 1..SMAX-1 are allocated lazily and
// null while Cold. host[s] is non-null when the buffer lives in mapped pinned host memory.
struct SlotBuf {
    uint8_t* dev[SMAX] = {};
    uint8_t* host[SMAX] = {};
    size_t bytes = 0;
    bool zero_init = false;  // true for small recurrent/conv state; false for KV/pool written before read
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
        if (a >= b && a - b < bufs[i].bytes) return {(size_t)(a - b), (int)i, false};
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
        if (a >= b && a - b < bufs[i].bytes) return {(size_t)(a - b), (int)i, true};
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
        for (int s = 0; s < SMAX; s++) active_[s] = (s == 0) || (!lazy && s < n_seqs_);
    }

    int seqs() const { return n_seqs_; }
    bool is_active(int s) const { return s >= 0 && s < n_seqs_ && s < SMAX && active_[s]; }

    int active_count() const {
        int n = 0;
        for (int s = 0; s < n_seqs_ && s < SMAX; s++) n += active_[s] ? 1 : 0;
        return n;
    }

    bool can_activate(int s) const { return s > 0 && s < n_seqs_ && s < SMAX && !active_[s]; }
    bool can_deactivate(int s, bool busy) const { return s > 0 && s < n_seqs_ && s < SMAX && active_[s] && !busy; }

    void mark_active(int s) {
        if (s >= 0 && s < n_seqs_ && s < SMAX) active_[s] = true;
    }

    void mark_cold(int s) {
        if (s > 0 && s < n_seqs_ && s < SMAX) active_[s] = false;
    }

private:
    int n_seqs_ = 1;
    bool active_[SMAX] = {true};
};

// VRAM bytes owned by one sequence slot (device-only buffers; pinned host buffers have host[0] != nullptr).
inline size_t slot_vram_bytes(const std::vector<SlotBuf>& bufs) {
    size_t bytes = 0;
    for (const SlotBuf& b : bufs)
        if (!b.host[0]) bytes += b.bytes;
    return bytes;
}

// VRAM bytes deferred by slots that are currently Cold.
inline size_t cold_slot_vram_bytes(const std::vector<SlotBuf>& bufs, const SlotTable& table) {
    const int cold = table.seqs() - table.active_count();
    return cold > 0 ? (size_t)cold * slot_vram_bytes(bufs) : 0;
}

// Pinned host bytes owned by one sequence slot (mapped host buffers plus the pinned restore point).
inline size_t slot_pin_bytes(const std::vector<SlotBuf>& bufs, size_t state_bytes) {
    size_t bytes = state_bytes;
    for (const SlotBuf& b : bufs)
        if (b.host[0]) bytes += b.bytes;
    return bytes;
}

// Pinned host bytes deferred by slots that are currently Cold (reserved in GTT so lazy activation stays in GTT).
inline size_t cold_slot_pin_bytes(const std::vector<SlotBuf>& bufs, const SlotTable& table, size_t state_bytes) {
    const int cold = table.seqs() - table.active_count();
    return cold > 0 ? (size_t)cold * slot_pin_bytes(bufs, state_bytes) : 0;
}

}  // namespace tona::backend
