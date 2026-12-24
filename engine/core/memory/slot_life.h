// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Lifecycle of per-slot storage that is allocated on first use and given back when the server parks an idle
// conversation. Slot 0 is always allocated; slots 1..n_seqs-1 hold nothing until a pass or a restore needs them.
// Pure host bookkeeping on top of SlotTable (slot_patch.h), shared by every backend that implements
// Backend::slot_active and Backend::deactivate_slot, so the rules (slot 0 stays, a slot with an uncommitted pass stays,
// a failed allocation leaves the slot cold) exist once.
#pragma once

#include <cstddef>

#include "core/backend_types.h"
#include "core/memory/slot_patch.h"

namespace tona::backend {

class SlotLife {
public:
    void init(int n_seqs) {
        table_.init(n_seqs, true);
        for (size_t& b : held_) b = 0;
    }

    int seqs() const { return table_.seqs(); }
    bool active(int s) const { return table_.is_active(s); }
    int active_count() const { return table_.active_count(); }
    const SlotTable& table() const { return table_; }

    // Slot 0 records the bytes its constructor allocated.
    void set_base_bytes(size_t bytes) { held_[0] = bytes; }

    // Makes the storage of `s` exist. `alloc(s)` returns the bytes it allocated; when it throws, `s` stays cold and
    // the exception goes on. Returns true when storage was allocated by this call.
    template <class Alloc>
    bool ensure(int s, Alloc&& alloc) {
        if (s < 0 || s >= table_.seqs() || table_.is_active(s)) return false;
        held_[s] = alloc(s);
        table_.mark_active(s);
        return true;
    }

    // Gives the storage of `s` back through `release(s)` unless it is slot 0, already cold, or `busy` (a pass of any
    // slot has not committed yet). Returns whether the slot went cold.
    template <class Release>
    bool release(int s, bool busy, Release&& rel) {
        if (!table_.can_deactivate(s, busy)) return false;
        rel(s);
        held_[s] = 0;
        table_.mark_cold(s);
        return true;
    }

    size_t held_bytes(int s) const { return s >= 0 && s < SMAX ? held_[s] : 0; }
    size_t total_held_bytes() const {
        size_t n = 0;
        for (int s = 0; s < table_.seqs() && s < SMAX; ++s) n += held_[s];
        return n;
    }

private:
    SlotTable table_;
    size_t held_[SMAX] = {};
};

}  // namespace tona::backend
