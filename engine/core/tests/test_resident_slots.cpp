// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// ResidentSlots (core/memory/resident_slots.h) on a fake device: the state of a conversation is a number that the
// "device" holds for one slot at a time. Turns alternate without mixing states, a failed export leaves the device as
// it was, a failed import leaves the device without an owner and the host copy valid, and a reserve names the slot
// whose rows are in the way.
#include <stdexcept>
#include <vector>

#include "core/memory/resident_slots.h"
#include "testing/test_support.h"

namespace {

struct Fake {
    int device = -1;  // the state on the device: the slot number that wrote it, or -1 blank
    int copy[2] = {-1, -1};
    bool has[2] = {false, false};
    bool fail_export = false;
    int64_t row0 = 0, rows = 0;
    std::vector<int64_t> moves;
    void bind(int64_t r0, int64_t n) { row0 = r0, rows = n; }
    void move_rows(int64_t from, int64_t to, int64_t n) {
        moves.push_back(from), moves.push_back(to), moves.push_back(n);
    }
    void export_live(int slot) {
        if (fail_export) throw std::runtime_error("export failed");
        copy[slot] = device, has[slot] = true;
    }
    void import_live(int slot) { device = copy[slot]; }
    void blank() { device = -1; }
    void drop(int slot) { has[slot] = false; }
    void drop_copy(int slot) { has[slot] = false; }
    bool has_copy(int slot) const { return has[slot]; }
};

void test_turns_keep_each_state() {
    Fake f;
    tona::backend::ResidentSlots<Fake> s(f);
    s.set_rows(512);
    s.use(0);
    EXPECT(s.reserve(100));
    s.ensure_loaded();
    f.device = 10;  // slot 0 writes its state
    s.use(1);
    EXPECT(s.reserve(100));
    s.ensure_loaded();  // slot 0 goes out, slot 1 starts blank
    EXPECT(f.device == -1 && f.copy[0] == 10);
    f.device = 20;
    s.use(0);
    s.ensure_loaded();
    EXPECT(f.device == 10 && s.loaded() == 0);
    s.use(1);
    s.ensure_loaded();
    EXPECT(f.device == 20);
    EXPECT(f.row0 >= 64 && s.region_rows() >= 100);  // slot 1 sits above slot 0
}

void test_a_failed_export_changes_nothing() {
    Fake f;
    tona::backend::ResidentSlots<Fake> s(f);
    s.set_rows(512);
    s.use(0);
    EXPECT(s.reserve(10));
    s.ensure_loaded();
    f.device = 10;
    s.use(1);
    EXPECT(s.reserve(10));
    f.fail_export = true;
    bool threw = false;
    try {
        s.ensure_loaded();
    } catch (const std::exception&) {
        threw = true;
    }
    EXPECT(threw && f.device == 10 && s.loaded() == 0);
}

void test_a_failed_import_leaves_no_owner_and_a_valid_copy() {
    Fake f;
    tona::backend::ResidentSlots<Fake> s(f);
    s.set_rows(512);
    s.use(0);
    EXPECT(s.reserve(10));
    s.ensure_loaded();
    f.device = 10;
    s.use(1);
    EXPECT(s.reserve(10));
    s.ensure_loaded();
    f.device = 20;
    s.use(0);
    s.inject_import_fault();
    bool threw = false;
    try {
        s.ensure_loaded();
    } catch (const std::exception&) {
        threw = true;
    }
    EXPECT(threw && s.loaded() == -1 && f.has[0] && f.copy[0] == 10 && f.has[1] && f.copy[1] == 20);
    s.ensure_loaded();  // the second try works with the copy that was kept
    EXPECT(f.device == 10 && s.loaded() == 0);
}

void test_reserve_names_the_slot_in_the_way() {
    Fake f;
    tona::backend::ResidentSlots<Fake> s(f);
    s.set_rows(256);
    s.use(0);
    EXPECT(s.reserve(10));
    s.use(1);
    EXPECT(s.reserve(10));
    s.use(0);
    EXPECT(!s.reserve(250) && s.blocker() == 1);
    EXPECT(s.deactivate(1));
    EXPECT(s.reserve(250) && s.region_rows() >= 250);
    s.use(1);
    EXPECT(s.reserve(10));
    EXPECT(s.deactivate(0));
    s.use(1);
    EXPECT(s.reserve(200) && f.moves.size() == 3);  // moved down to row 0
}

// fits() answers for any slot, running or cold, as reserve() would, clamps to the buffer, and changes nothing
void test_fits_matches_reserve_and_changes_nothing() {
    Fake f;
    tona::backend::ResidentSlots<Fake> s(f);
    s.set_rows(256);
    s.use(0);
    EXPECT(s.reserve(10));
    s.use(1);
    EXPECT(s.reserve(10));
    s.use(0);
    const int64_t moves = (int64_t)f.moves.size(), rows = s.region_rows();
    EXPECT(!s.fits(0, 250) && !s.reserve(250));  // slot 1 sits behind
    EXPECT(s.fits(0, 20) && s.fits(1, 20));
    EXPECT(s.fits(1, 100000) == s.fits(1, 256));  // clamped to the buffer like reserve
    EXPECT(s.cur() == 0 && s.region_rows() == rows && (int64_t)f.moves.size() == moves);
    EXPECT(s.deactivate(1));
    EXPECT(s.fits(0, 250) && s.fits(1, 10));  // slot 1 is cold now: it would be placed again
    EXPECT(s.reserve(250));
}

void test_released_slot_binds_empty_while_other_owns_rows() {
    Fake f;
    tona::backend::ResidentSlots<Fake> s(f);
    s.set_rows(512);
    s.use(0);
    EXPECT(s.reserve(100));
    s.use(1);
    EXPECT(s.reserve(100));
    s.use(0);
    s.reset();
    EXPECT(f.row0 == 0 && f.rows == 0 && s.region_rows() == 0);
    EXPECT(s.deactivate(1));
    s.use(0);
    EXPECT(f.row0 == 0 && f.rows == 512 && s.region_rows() == 512);
    EXPECT(s.reserve(100));
    s.use(1);
    EXPECT(s.reserve(100));
    EXPECT(s.deactivate(1));
    EXPECT(f.row0 == 0 && f.rows == 0 && s.region_rows() == 0);
}

}  // namespace

int main() {
    return tona::test::run("resident_slots", [] {
        test_turns_keep_each_state();
        test_a_failed_export_changes_nothing();
        test_a_failed_import_leaves_no_owner_and_a_valid_copy();
        test_reserve_names_the_slot_in_the_way();
        test_fits_matches_reserve_and_changes_nothing();
        test_released_slot_binds_empty_while_other_owns_rows();
    });
}
