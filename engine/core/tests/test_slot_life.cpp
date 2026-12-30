// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// backend/slot_life.h: slots 1.. hold nothing until used, give their storage back when idle, keep slot 0.
#include <stdexcept>

#include "core/memory/slot_life.h"
#include "testing/test_support.h"

namespace {

using namespace tona::backend;

void test_cold_until_used() {
    SlotLife life;
    life.init(3);
    life.set_base_bytes(100);
    EXPECT(life.active(0) && !life.active(1) && !life.active(2));
    EXPECT(life.total_held_bytes() == 100);
    int calls = 0;
    const auto alloc = [&](int s) {
        ++calls;
        return size_t{10} * static_cast<size_t>(s);
    };
    EXPECT(life.ensure(1, alloc) && life.active(1) && calls == 1);
    EXPECT(!life.ensure(1, alloc) && calls == 1);  // already allocated: no second allocation
    EXPECT(!life.ensure(0, alloc) && !life.ensure(3, alloc) && !life.ensure(-1, alloc));
    EXPECT(life.held_bytes(1) == 10 && life.total_held_bytes() == 110);
}

void test_failed_allocation_stays_cold() {
    SlotLife life;
    life.init(2);
    bool threw = false;
    try {
        life.ensure(1, [](int) -> size_t { throw std::runtime_error("out of memory"); });
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT(threw && !life.active(1) && life.held_bytes(1) == 0);
    EXPECT(life.ensure(1, [](int) { return size_t{5}; }) && life.active(1));
}

void test_release_rules() {
    SlotLife life;
    life.init(3);
    life.ensure(1, [](int) { return size_t{8}; });
    int freed = 0;
    const auto rel = [&](int) { ++freed; };
    EXPECT(!life.release(0, false, rel) && freed == 0);                   // slot 0 stays
    EXPECT(!life.release(2, false, rel) && freed == 0);                   // cold already
    EXPECT(!life.release(1, true, rel) && freed == 0 && life.active(1));  // an uncommitted pass runs
    EXPECT(life.release(1, false, rel) && freed == 1 && !life.active(1) && life.held_bytes(1) == 0);
    EXPECT(life.ensure(1, [](int) { return size_t{8}; }));  // comes back on use
}

}  // namespace

int main() {
    test_cold_until_used();
    test_failed_allocation_stays_cold();
    test_release_rules();
    return tona::test::finish("slot_life");
}
