// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Two conversations resident in one backend whose per-conversation device state (recurrent histories, window rings,
// drafter state) is one set of buffers (#1638, Inkling on HIP and CUDA): their KV rows sit in two regions of the
// global caches (kv_regions.h), and the state buffers are swapped through host memory when the turn passes on (the
// server runs one conversation per turn, Backend::slot_state_swap). This header holds the part that is the same on
// every backend: which slot runs, which one the device buffers belong to, placing and growing the regions, and the
// order and the failure rules of a swap. The backend supplies only the copies (Ops).
//
// A swap that fails half way leaves a defined state: the outgoing state is copied out first, and a failure there
// leaves it on the device (nothing changed); from then on the device belongs to no conversation (loaded() == -1)
// until the incoming state is whole, so no pass can run on a half written state, and the host copy of the incoming
// state stays valid for a second try.
//
// Ops (all between passes):
//   void bind(int64_t row0, int64_t rows);      the kernels work in these rows (the region of the running slot)
//   void move_rows(int64_t from, int64_t to, int64_t rows);
//   void export_live(int slot);                 device state -> host copy of `slot` (throws: device unchanged)
//   void import_live(int slot);                 host copy of `slot` -> device (throws: the copy stays valid)
//   void blank();                               the device state of a conversation that starts
//   void drop(int slot);                        forget everything of `slot`: its host copy and its other state
//   void drop_copy(int slot);                   forget only the host copy (the state is on the device now)
//   bool has_copy(int slot) const;              `slot` has a host copy of its state
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

#include "core/memory/kv_regions.h"

namespace tona::backend {

template <class Ops, int N = 2>
class ResidentSlots {
public:
    explicit ResidentSlots(Ops& ops) : ops_(ops) {}

    // The rows the caches hold now (the plan, after the KV fit)
    void set_rows(int64_t total) { regions_ = KvRegions(total), total_ = total; }
    int cur() const { return cur_; }
    int loaded() const { return loaded_; }
    int blocker() const { return blocker_; }
    // The rows of each resident conversation (a lend copies exactly these)
    const KvRegions& regions() const { return regions_; }
    bool active(int s) const { return s == cur_ || regions_.find(s) != nullptr; }
    int64_t region_rows() const {
        const KvSeg* r = regions_.find(cur_);
        if (r) return r->rows;
        return other_owns() ? 0 : total_;
    }
    void note_used(int64_t pos) { regions_.note_used(cur_, pos); }
    // Test only: the next import of a state into the device fails once
    void inject_import_fault() { fault_ = true; }

    void use(int s) {
        if (s < 0 || s >= N) throw std::out_of_range("resident slots: no such slot");
        cur_ = s;
        bind();  // cheap; the state follows at the first pass of the slot (ensure_loaded)
    }

    // The slot leaves: its rows are free and its state is gone
    bool deactivate(int s) {
        if (s < 0 || s >= N) return false;
        regions_.release(s);
        ops_.drop(s);
        if (loaded_ == s) loaded_ = -1;
        if (s == cur_) bind();
        return true;
    }

    // The running slot has the rows for `need` positions: its region is placed, grown into a free neighbor, or moved
    // down to a free start. false: blocker() names the slot that holds the rows after it (or -1: the buffer is full).
    bool reserve(int64_t need) {
        blocker_ = -1;
        need = std::min(need, total_);
        if (!regions_.find(cur_) && !regions_.place(cur_)) return blocked();
        for (;;) {
            const KvGrow g = regions_.grow(cur_, need);
            if (g.kind == KvGrow::Ok) break;
            if (g.kind == KvGrow::Evict) return blocker_ = g.victim, false;
            if (g.kind == KvGrow::Full) return false;
            ops_.move_rows(g.move.from, g.move.to, g.move.rows);
        }
        bind();
        return true;
    }

    // Read-only form of reserve for any slot, running or cold: would it get the rows for `need` positions?
    bool fits(int slot, int64_t need) const { return regions_.fits(slot, std::min(need, total_)); }

    // The device buffers hold the state of the running slot. `import` false: the caller overwrites the state at once.
    void ensure_loaded(bool import = true) {
        if (loaded_ == cur_) return;
        if (loaded_ >= 0) {
            ops_.export_live(loaded_);  // a failure here leaves the device as it was
            loaded_ = -1;
        }
        bind();
        if (import) {
            if (fault_) fault_ = false, throw std::runtime_error("resident slots: state import failed (injected)");
            if (ops_.has_copy(cur_))
                ops_.import_live(cur_);
            else
                ops_.blank();
        }
        loaded_ = cur_;
        ops_.drop_copy(cur_);
    }

    // A slot starts over (reset): rows and state of the running slot are gone
    void reset() {
        regions_.release(cur_);
        ops_.drop(cur_);
        if (loaded_ == cur_) ops_.blank();
        bind();
    }

private:
    bool blocked() {
        for (int o = 0; o < N; o++)
            if (o != cur_ && regions_.find(o)) blocker_ = o;
        return false;
    }
    bool other_owns() const {
        for (int o = 0; o < N; o++)
            if (o != cur_ && regions_.find(o)) return true;
        return false;
    }
    void bind() {
        const KvSeg* r = regions_.find(cur_);
        if (r)
            ops_.bind(r->row0, r->rows);
        else if (other_owns())
            ops_.bind(0, 0);
        else
            ops_.bind(0, total_);
    }

    Ops& ops_;
    KvRegions regions_{0};
    int64_t total_ = 0;
    int cur_ = 0, loaded_ = 0, blocker_ = -1;
    bool fault_ = false;
};

}  // namespace tona::backend
