// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// backend/slot_patch.h: canonical SeqPtrPatch recording/application and lazy slot lifecycle tracking.
#include <array>
#include <cstdint>
#include <vector>

#include "core/memory/slot_patch.h"
#include "testing/test_support.h"

namespace {

using namespace tona::backend;

struct TestOp {
    void* p[14] = {};
};

void test_find_and_resolve_valid() {
    std::array<uint8_t, 64> dev0_a{}, dev1_a{};
    std::array<uint8_t, 128> dev0_b{}, host0_b{}, dev1_b{}, host1_b{};

    std::vector<SlotBuf> bufs(2);
    bufs[0].dev[0] = dev0_a.data();
    bufs[0].dev[1] = dev1_a.data();
    bufs[0].bytes = dev0_a.size();
    bufs[1].dev[0] = dev0_b.data();
    bufs[1].host[0] = host0_b.data();
    bufs[1].dev[1] = dev1_b.data();
    bufs[1].host[1] = host1_b.data();
    bufs[1].bytes = dev0_b.size();

    const SlotPtrRef r0 = find_slot_dev_ptr(bufs, 0, dev0_a.data());
    EXPECT(r0.found() && r0.buf_idx == 0 && r0.off == 0 && !r0.is_host);
    EXPECT(resolve_slot_ptr(bufs, r0, 1) == dev1_a.data());

    const SlotPtrRef r_mid = find_slot_dev_ptr(bufs, 0, dev0_a.data() + 37);
    EXPECT(r_mid.found() && r_mid.buf_idx == 0 && r_mid.off == 37);
    EXPECT(resolve_slot_ptr(bufs, r_mid, 1) == dev1_a.data() + 37);

    const SlotPtrRef r_last = find_slot_dev_ptr(bufs, 0, dev0_a.data() + 63);
    EXPECT(r_last.found() && r_last.off == 63);
    EXPECT(!find_slot_dev_ptr(bufs, 0, dev0_a.data() + 64).found());

    const SlotPtrRef rh = find_slot_host_ptr(bufs, 0, host0_b.data() + 16);
    EXPECT(rh.found() && rh.buf_idx == 1 && rh.off == 16 && rh.is_host);
    EXPECT(resolve_slot_ptr(bufs, rh, 1) == host1_b.data() + 16);

    const SlotPtrRef rf_dev = find_slot_ptr(bufs, 0, dev0_b.data() + 8);
    EXPECT(rf_dev.found() && !rf_dev.is_host && rf_dev.off == 8);
    const SlotPtrRef rf_host = find_slot_ptr(bufs, 0, host0_b.data() + 24);
    EXPECT(rf_host.found() && rf_host.is_host && rf_host.off == 24);
}

void test_find_and_resolve_cold_and_invalid() {
    std::array<uint8_t, 64> dev0{}, host0{}, shared{};
    std::vector<SlotBuf> bufs(1);
    bufs[0].dev[0] = dev0.data();
    bufs[0].host[0] = host0.data();
    bufs[0].bytes = dev0.size();

    const SlotPtrRef r_dev = find_slot_dev_ptr(bufs, 0, dev0.data() + 4);
    const SlotPtrRef r_host = find_slot_host_ptr(bufs, 0, host0.data() + 4);

    // Cold slot 2 is unallocated
    EXPECT(resolve_slot_ptr(bufs, r_dev, 2) == nullptr);
    EXPECT(resolve_slot_ptr(bufs, r_host, 2) == nullptr);
    EXPECT(!find_slot_dev_ptr(bufs, 2, dev0.data()).found());
    EXPECT(!find_slot_host_ptr(bufs, 2, host0.data()).found());

    // Null, shared, and out-of-range lookups
    EXPECT(!find_slot_ptr(bufs, 0, nullptr).found());
    EXPECT(!find_slot_ptr(bufs, 0, shared.data()).found());
    EXPECT(!find_slot_dev_ptr(bufs, -1, dev0.data()).found());
    EXPECT(!find_slot_dev_ptr(bufs, SMAX, dev0.data()).found());
    EXPECT(!find_slot_host_ptr(bufs, -1, host0.data()).found());
    EXPECT(!find_slot_host_ptr(bufs, SMAX, host0.data()).found());
    EXPECT(resolve_slot_ptr(bufs, SlotPtrRef{}, 0) == nullptr);
    EXPECT(resolve_slot_ptr(bufs, r_dev, -1) == nullptr);
    EXPECT(resolve_slot_ptr(bufs, r_dev, SMAX) == nullptr);
    EXPECT(resolve_slot_ptr(bufs, SlotPtrRef{0, 99, false}, 0) == nullptr);
}

void test_record_and_rebind_cycle() {
    std::array<uint8_t, 64> b0_s0{}, b0_s1{}, b0_s1_realloc{};
    std::array<uint8_t, 96> b1_s0{}, b1_s1{};
    std::array<uint8_t, 32> shared{};

    std::vector<SlotBuf> bufs(2);
    bufs[0].dev[0] = b0_s0.data();
    bufs[0].bytes = b0_s0.size();
    bufs[1].dev[0] = b1_s0.data();
    bufs[1].bytes = b1_s0.size();

    std::vector<TestOp> tmpl(2);
    tmpl[0].p[0] = shared.data();
    tmpl[0].p[3] = b0_s0.data() + 12;
    tmpl[0].p[7] = b1_s0.data();
    tmpl[1].p[2] = b1_s0.data() + 48;
    tmpl[1].p[13] = shared.data() + 4;

    const std::vector<SeqPtrPatch> patches = record_op_patches(tmpl, bufs);
    EXPECT(patches.size() == 3);
    EXPECT(patches[0].op == 0 && patches[0].arg == 3 && patches[0].buf_idx == 0 && patches[0].off == 12);
    EXPECT(patches[1].op == 0 && patches[1].arg == 7 && patches[1].buf_idx == 1 && patches[1].off == 0);
    EXPECT(patches[2].op == 1 && patches[2].arg == 2 && patches[2].buf_idx == 1 && patches[2].off == 48);

    // Cold slot 1 nulls patched slots while leaving shared pointers untouched
    std::vector<TestOp> prog = tmpl;
    apply_seq_patches(prog.data(), prog.size(), patches, bufs, 1);
    EXPECT(prog[0].p[0] == shared.data() && prog[1].p[13] == shared.data() + 4);
    EXPECT(prog[0].p[3] == nullptr && prog[0].p[7] == nullptr && prog[1].p[2] == nullptr);

    // Activate slot 1, deactivate, and reactivate at a new base address
    bufs[0].dev[1] = b0_s1.data();
    bufs[1].dev[1] = b1_s1.data();
    apply_seq_patches(prog.data(), prog.size(), patches, bufs, 1);
    EXPECT(prog[0].p[3] == b0_s1.data() + 12 && prog[0].p[7] == b1_s1.data());
    EXPECT(prog[1].p[2] == b1_s1.data() + 48);

    bufs[0].dev[1] = nullptr;
    bufs[1].dev[1] = nullptr;
    apply_seq_patches(prog.data(), prog.size(), patches, bufs, 1);
    EXPECT(prog[0].p[3] == nullptr && prog[1].p[2] == nullptr);

    bufs[0].dev[1] = b0_s1_realloc.data();
    bufs[1].dev[1] = b1_s1.data();
    apply_seq_patches(prog.data(), prog.size(), patches, bufs, 1);
    EXPECT(prog[0].p[3] == b0_s1_realloc.data() + 12);
}

void test_apply_patches_bounds() {
    std::array<uint8_t, 32> b0_s0{}, b0_s1{}, shared{};
    std::vector<SlotBuf> bufs(1);
    bufs[0].dev[0] = b0_s0.data();
    bufs[0].dev[1] = b0_s1.data();
    bufs[0].bytes = b0_s0.size();

    std::vector<TestOp> prog(1);
    prog[0].p[0] = shared.data();
    const std::vector<SeqPtrPatch> bad = {{0, -1, 0, 0}, {0, 99, 0, 0}, {0, 0, -1, 0},
                                          {0, 0, 14, 0}, {0, 0, 0, -1}, {0, 0, 0, 99}};
    apply_seq_patches<TestOp>(nullptr, 0, bad, bufs, 1);
    apply_seq_patches(prog.data(), prog.size(), bad, bufs, -1);
    apply_seq_patches(prog.data(), prog.size(), bad, bufs, SMAX);
    apply_seq_patches(prog.data(), prog.size(), bad, bufs, 1);
    EXPECT(prog[0].p[0] == shared.data());
}

void test_slot_table_lazy() {
    SlotTable lazy;
    lazy.init(SMAX, true);
    EXPECT(lazy.seqs() == SMAX && lazy.active_count() == 1);
    EXPECT(lazy.is_active(0) && !lazy.is_active(1) && !lazy.is_active(SMAX - 1));
    EXPECT(!lazy.is_active(-1) && !lazy.is_active(SMAX));

    // Slot 0 cannot be deactivated
    EXPECT(!lazy.can_activate(0) && !lazy.can_deactivate(0, false));
    lazy.mark_cold(0);
    EXPECT(lazy.is_active(0));

    // Activate, refuse deactivation while busy, deactivate when idle, reactivate
    EXPECT(lazy.can_activate(1) && !lazy.can_deactivate(1, false));
    lazy.mark_active(1);
    EXPECT(lazy.is_active(1) && lazy.active_count() == 2);
    EXPECT(!lazy.can_activate(1) && !lazy.can_deactivate(1, true) && lazy.can_deactivate(1, false));
    lazy.mark_cold(1);
    EXPECT(!lazy.is_active(1) && lazy.active_count() == 1);
    lazy.mark_active(1);
    EXPECT(lazy.is_active(1) && lazy.active_count() == 2);
}

void test_slot_table_eager_and_bounds() {
    SlotTable eager;
    eager.init(3, false);
    EXPECT(eager.seqs() == 3 && eager.active_count() == 3);
    EXPECT(eager.is_active(0) && eager.is_active(1) && eager.is_active(2) && !eager.is_active(3));

    eager.mark_active(-1);
    eager.mark_active(SMAX);
    eager.mark_cold(-1);
    eager.mark_cold(SMAX);
    EXPECT(eager.active_count() == 3);

    SlotTable clamped;
    clamped.init(0, true);
    EXPECT(clamped.seqs() == 1 && clamped.active_count() == 1);
    clamped.init(99, false);
    EXPECT(clamped.seqs() == SMAX && clamped.active_count() == SMAX);
}

void test_slot_vram_accounting() {
    std::array<uint8_t, 64> vram_a{}, vram_b{}, pin_dev{}, pin_host{};
    std::vector<SlotBuf> bufs(3);
    bufs[0].dev[0] = vram_a.data();
    bufs[0].bytes = 4096;
    bufs[1].dev[0] = pin_dev.data();
    bufs[1].host[0] = pin_host.data();  // pinned host buffer: excluded from VRAM
    bufs[1].bytes = 8192;
    bufs[2].dev[0] = vram_b.data();
    bufs[2].bytes = 2048;

    EXPECT(slot_vram_bytes({}) == 0);
    EXPECT(slot_vram_bytes(bufs) == 6144);

    SlotTable lazy;
    lazy.init(4, true);
    EXPECT(cold_slot_vram_bytes(bufs, lazy) == size_t{3} * 6144);
    lazy.mark_active(1);
    EXPECT(cold_slot_vram_bytes(bufs, lazy) == size_t{2} * 6144);
    lazy.mark_active(2);
    lazy.mark_active(3);
    EXPECT(cold_slot_vram_bytes(bufs, lazy) == 0);
    lazy.mark_cold(2);
    EXPECT(cold_slot_vram_bytes(bufs, lazy) == 6144);

    SlotTable eager;
    eager.init(4, false);
    EXPECT(cold_slot_vram_bytes(bufs, eager) == 0);

    SlotTable single;
    single.init(1, true);
    EXPECT(cold_slot_vram_bytes(bufs, single) == 0);
}

void test_slot_pin_accounting_and_zero_init() {
    std::array<uint8_t, 64> vram_a{}, pin_dev{}, pin_host{};
    std::vector<SlotBuf> bufs(2);
    bufs[0].dev[0] = vram_a.data();
    bufs[0].bytes = 4096;
    bufs[0].zero_init = true;
    bufs[1].dev[0] = pin_dev.data();
    bufs[1].host[0] = pin_host.data();
    bufs[1].bytes = 8192;

    EXPECT(bufs[0].zero_init && !bufs[1].zero_init);
    EXPECT(slot_pin_bytes({}, 512) == 512);
    EXPECT(slot_pin_bytes(bufs, 512) == 8704);

    SlotTable lazy;
    lazy.init(4, true);
    EXPECT(cold_slot_pin_bytes(bufs, lazy, 512) == size_t{3} * 8704);
    lazy.mark_active(1);
    EXPECT(cold_slot_pin_bytes(bufs, lazy, 512) == size_t{2} * 8704);
    lazy.mark_active(2);
    lazy.mark_active(3);
    EXPECT(cold_slot_pin_bytes(bufs, lazy, 512) == 0);
    lazy.mark_cold(2);
    EXPECT(cold_slot_pin_bytes(bufs, lazy, 512) == 8704);

    SlotTable eager;
    eager.init(4, false);
    EXPECT(cold_slot_pin_bytes(bufs, eager, 512) == 0);
}

}  // namespace

int main() {
    test_find_and_resolve_valid();
    test_find_and_resolve_cold_and_invalid();
    test_record_and_rebind_cycle();
    test_apply_patches_bounds();
    test_slot_table_lazy();
    test_slot_table_eager_and_bounds();
    test_slot_vram_accounting();
    test_slot_pin_accounting_and_zero_init();
    return tona::test::finish("slot_patch");
}
