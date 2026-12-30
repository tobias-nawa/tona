// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// backend/kv_dynamic.h and backend/slot_patch.h Stage 2b dynamic KV primitives:
// stepped RAM KV sizing, multi-layer row-major prefix copy preservation, monotonic VMM VA ledger state machine,
// and stepped/VMM cold-slot GTT and VRAM headroom accounting.
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "core/memory/kv_dynamic.h"
#include "core/memory/slot_patch.h"
#include "testing/test_support.h"

namespace {

using namespace tona::backend;

void test_geometric_step_sizing() {
    constexpr int64_t kMax = 262144;
    EXPECT(kv_step_init(kMax) == 16384);
    EXPECT(kv_step_init(8192) == 8192);
    EXPECT(kv_step_init(kMax, 0) == kMax);
    EXPECT(kv_step_init(0) == 0);
    EXPECT(kv_step_init(-5) == 0);

    // No-op when needed <= current capacity
    EXPECT(kv_next_step(16384, 1, kMax) == 16384);
    EXPECT(kv_next_step(16384, 16384, kMax) == 16384);

    // Exact geometric ladder: 16K -> 32K -> 64K -> 128K -> 256K
    EXPECT(kv_next_step(16384, 16385, kMax) == 32768);
    EXPECT(kv_next_step(32768, 32769, kMax) == 65536);
    EXPECT(kv_next_step(65536, 65537, kMax) == 131072);
    EXPECT(kv_next_step(131072, 131073, kMax) == 262144);
    EXPECT(kv_next_step(262144, 262144, kMax) == 262144);

    // Direct jump across multiple steps for a large prompt
    EXPECT(kv_next_step(16384, 50000, kMax) == 65536);
    EXPECT(kv_next_step(16384, 200000, kMax) == 262144);

    // Non-power-of-two max_ctx cap (140,000)
    EXPECT(kv_next_step(16384, 132000, 140000) == 140000);
    EXPECT(kv_next_step(131072, 140000, 140000) == 140000);
    EXPECT(kv_next_step(16384, 150000, 140000) == 140000);

    // Starting from 0 capacity and invalid max_cells
    EXPECT(kv_next_step(0, 1000, kMax) == 16384);
    EXPECT(kv_next_step(0, 40000, kMax) == 65536);
    EXPECT(kv_next_step(0, 100, 0) == 0);
}

void test_kv_geometry_all_architectures() {
    // Coder (qwen4exp): KV row = 1152 B, QSA indexer pool = 128 floats (512 B) per 4-token block (+1)
    const KvBufGeo coder_kv{1152, 262144, 0, 1, 0};
    EXPECT(coder_kv.active());
    EXPECT(coder_kv.cells_for_pos(0) == 0);
    EXPECT(coder_kv.cells_for_pos(2000) == 2000);
    EXPECT(coder_kv.bytes_for_cells(16384) == size_t{16384} * 1152);
    EXPECT(coder_kv.cells_for_pos(300000) == 262144);

    const KvBufGeo coder_pool{512, 262144 / 4 + 1, 0, 4, 1};
    EXPECT(coder_pool.cells_for_pos(0) == 0);
    EXPECT(coder_pool.cells_for_pos(1) == 1);
    EXPECT(coder_pool.cells_for_pos(4) == 2);
    EXPECT(coder_pool.cells_for_pos(16384) == 4097);
    EXPECT(coder_pool.cells_for_pos(262144) == 65537);
    EXPECT(coder_pool.bytes_for_cells(65537) == size_t{65537} * 512);

    // Ornith / Bolt split hot + cold KV: hot = 128000 in VRAM, cold = [128000 .. 262144) in RAM
    const KvBufGeo hot_kv{1152, 128000, 0, 1, 0};
    const KvBufGeo cold_kv{1152, 262144 - 128000, 128000, 1, 0};
    EXPECT(hot_kv.cells_for_pos(2000) == 2000);
    EXPECT(hot_kv.cells_for_pos(200000) == 128000);
    EXPECT(cold_kv.cells_for_pos(2000) == 0);
    EXPECT(cold_kv.cells_for_pos(128000) == 0);
    EXPECT(cold_kv.cells_for_pos(128512) == 512);
    EXPECT(cold_kv.cells_for_pos(262144) == 262144 - 128000);

    // Inactive geometry guards
    const KvBufGeo empty{};
    EXPECT(!empty.active());
    EXPECT(empty.cells_for_pos(100) == 0);
    EXPECT(empty.bytes_for_cells(100) == 0);
    EXPECT(empty.prefix_copy_bytes(100, 100) == 0);
}

void test_prefix_copy_preserves_multilayer_kv_and_pool() {
    // Simulate 3 layers: (0) full KV, (1) split cold KV starting at hot=16, (2) QSA indexer pool (blk=4, +1)
    constexpr size_t kRow = 64;
    constexpr size_t kPoolRow = 32;
    const std::array<KvBufGeo, 3> geos = {
        KvBufGeo{kRow, 256, 0, 1, 0},
        KvBufGeo{kRow, 240, 16, 1, 0},
        KvBufGeo{kPoolRow, 65, 0, 4, 1},
    };
    const std::array<int64_t, 3> old_caps = {32, 32, 9};
    const std::array<int64_t, 3> new_caps = {64, 64, 17};
    constexpr int64_t kLivePos = 25;

    for (size_t layer = 0; layer < geos.size(); layer++) {
        const KvBufGeo& g = geos[layer];
        std::vector<uint8_t> old_buf(g.bytes_for_cells(old_caps[layer]), 0);
        for (size_t i = 0; i < old_buf.size(); i++) old_buf[i] = static_cast<uint8_t>((layer * 53 + i * 17 + 7) & 0xff);
        std::vector<uint8_t> new_buf(g.bytes_for_cells(new_caps[layer]), 0xCC);

        const size_t copied = kv_copy_prefix(new_buf.data(), old_buf.data(), g, kLivePos, old_caps[layer]);
        const size_t expected = g.prefix_copy_bytes(kLivePos, old_caps[layer]);
        EXPECT(copied == expected && copied > 0);
        EXPECT(std::memcmp(new_buf.data(), old_buf.data(), copied) == 0);
        // Tail beyond active prefix was not touched
        for (size_t i = copied; i < new_buf.size(); i++) EXPECT(new_buf[i] == 0xCC);
    }

    // Zero live tokens copies 0 bytes even when growing
    std::vector<uint8_t> dst(1024, 0xAA), src(512, 0x55);
    EXPECT(kv_copy_prefix(dst.data(), src.data(), geos[0], 0, 8) == 0);
    EXPECT(dst[0] == 0xAA);

    // Split cold KV with live_pos <= token_offset copies 0 bytes
    EXPECT(kv_copy_prefix(dst.data(), src.data(), geos[1], 16, 8) == 0);
    EXPECT(dst[0] == 0xAA);

    // live_pos exceeding old_cap_cells clamps safely to old_cap_cells
    EXPECT(geos[0].prefix_copy_bytes(100, 16) == size_t{16} * kRow);
}

void test_vmm_arena_tail_commit() {
    constexpr size_t kGran = 2ull << 20;
    constexpr uint64_t kBase = 0x100000000;
    VmmArenaState arena;
    arena.init(kBase, 32 * kGran, kGran, 6 * kGran);
    EXPECT(arena.ready());
    EXPECT(arena.granule() == kGran);
    EXPECT(arena.va_remaining() == 32 * kGran);
    EXPECT(arena.committed_total() == 0);
    EXPECT(arena.round_up(0) == 0);
    EXPECT(arena.round_up(1) == kGran);
    EXPECT(arena.round_up(kGran) == kGran);
    EXPECT(arena.round_up(kGran + 1) == 2 * kGran);

    // Reserve region 1 (10 MiB max -> 5 chunks reserved, 0 committed)
    VmmRegion r1 = arena.reserve_region(5 * kGran - 100);
    EXPECT(r1.valid());
    EXPECT(r1.base == kBase);
    EXPECT(r1.reserved == 5 * kGran);
    EXPECT(r1.committed == 0);
    EXPECT(arena.va_remaining() == 27 * kGran);

    // Monotonic tail growth: 0 -> 2 MiB -> 6 MiB, with O(1) no-op in between
    std::vector<VmmChunkSpec> added;
    EXPECT(arena.plan_commit(r1, 1024, added));
    EXPECT(added.size() == 1);
    EXPECT(added[0].va == kBase);
    EXPECT(added[0].bytes == kGran);
    EXPECT(arena.is_live(kBase, kGran));
    EXPECT(!arena.is_live(kBase + kGran, kGran));

    EXPECT(arena.plan_commit(r1, kGran, added));
    EXPECT(added.empty());
    EXPECT(r1.committed == kGran);

    EXPECT(arena.plan_commit(r1, 2 * kGran + 512, added));
    EXPECT(added.size() == 2);
    EXPECT(added[0].va == kBase + kGran);
    EXPECT(added[1].va == kBase + 2 * kGran);
    EXPECT(r1.base == kBase);
    EXPECT(r1.committed == 3 * kGran);
    EXPECT(arena.committed_total() == 3 * kGran);
    EXPECT(arena.live_chunks() == 3);
}

void test_vmm_arena_budget_and_release() {
    constexpr size_t kGran = 2ull << 20;
    constexpr uint64_t kBase = 0x100000000;
    VmmArenaState arena;
    arena.init(kBase, 32 * kGran, kGran, 6 * kGran);
    std::vector<VmmChunkSpec> added, freed;

    VmmRegion r1 = arena.reserve_region(5 * kGran);
    EXPECT(arena.plan_commit(r1, 3 * kGran, added));
    VmmRegion r2 = arena.reserve_region(4 * kGran);
    EXPECT(r2.base == kBase + 5 * kGran);
    EXPECT(arena.plan_commit(r2, 3 * kGran, added));
    EXPECT(arena.committed_total() == 6 * kGran);

    // Exceeding physical VRAM budget fails cleanly without mutating state
    EXPECT(!arena.plan_commit(r2, 4 * kGran, added));
    EXPECT(added.empty());
    EXPECT(r2.committed == 3 * kGran);

    // Release region 1: physical budget reclaimed, chunks marked dead in VaLedger
    EXPECT(arena.release_region(r1, freed) == 3 * kGran);
    EXPECT(freed.size() == 3);
    EXPECT(!r1.valid());
    EXPECT(!arena.is_live(kBase, kGran));
    EXPECT(arena.committed_total() == 3 * kGran);

    // Region 2 can now grow into reclaimed physical budget
    EXPECT(arena.plan_commit(r2, 4 * kGran, added));
    EXPECT(added.size() == 1);
    EXPECT(r2.committed == 4 * kGran);
    EXPECT(arena.release_region(r2, freed) == 4 * kGran);
    EXPECT(arena.committed_total() == 0);
}

void test_vmm_arena_abort_and_never_remap() {
    constexpr size_t kGran = 2ull << 20;
    constexpr uint64_t kBase = 0x100000000;
    VmmArenaState arena;
    arena.init(kBase, 32 * kGran, kGran, 6 * kGran);
    std::vector<VmmChunkSpec> added, freed;

    VmmRegion r1 = arena.reserve_region(4 * kGran);
    EXPECT(arena.plan_commit(r1, 2 * kGran, added));
    EXPECT(arena.release_region(r1, freed) == 2 * kGran);

    // New reservation gets strictly monotonic fresh VA (never reuses r1's dead VA range)
    VmmRegion r2 = arena.reserve_region(2 * kGran);
    EXPECT(r2.valid());
    EXPECT(r2.base == kBase + 4 * kGran);

    // Simulated GPU failure mid-commit: abort_tail marks failed chunks dead and restores budget
    EXPECT(arena.plan_commit(r2, 2 * kGran, added));
    EXPECT(added.size() == 2);
    arena.abort_tail(r2, 2);
    EXPECT(r2.committed == 0);
    EXPECT(arena.committed_total() == 0);
    EXPECT(!arena.is_live(r2.base, kGran));

    // Attempting to commit again over the dead VA is refused by VaLedger (ROCm/TheRock #8744 guard)
    const uint64_t refused_before = arena.refused();
    EXPECT(!arena.plan_commit(r2, kGran, added));
    EXPECT(arena.refused() > refused_before);
    EXPECT(arena.release_region(r2, freed) == 0);
    EXPECT(freed.empty());
}

void test_vmm_arena_va_exhaustion() {
    constexpr size_t kGran = 2ull << 20;
    VmmArenaState arena;
    arena.init(0x200000000, 4 * kGran, kGran);
    EXPECT(arena.reserve_region(0).valid() == false);
    VmmRegion a = arena.reserve_region(3 * kGran);
    EXPECT(a.valid() && arena.va_remaining() == kGran);
    // Request larger than remaining VA fails cleanly
    VmmRegion b = arena.reserve_region(2 * kGran);
    EXPECT(!b.valid() && arena.va_remaining() == kGran);
    // Exact fit succeeds
    VmmRegion c = arena.reserve_region(kGran);
    EXPECT(c.valid() && arena.va_remaining() == 0);
}

void test_stepped_and_vmm_slot_accounting() {
    // 1 fixed VRAM state buffer (150 MB), 1 VMM VRAM pool (442 MB max, 0 committed initially),
    // 1 stepped GTT RAM KV buffer (3.6 GB max, 226 MB initial step).
    std::array<uint8_t, 64> state0{}, vmm0{}, kv_dev0{}, kv_host0{};
    constexpr size_t kState = 150ull << 20;
    constexpr size_t kPoolMax = 442ull << 20;
    constexpr size_t kKvMax = 3600ull << 20;
    constexpr size_t kKvInit = 225ull << 20;

    std::vector<SlotBuf> bufs(3);
    bufs[0].dev[0] = state0.data();
    bufs[0].bytes = kState;
    bufs[0].cur_bytes[0] = kState;
    bufs[0].zero_init = true;

    bufs[1].dev[0] = vmm0.data();
    bufs[1].bytes = kPoolMax;
    bufs[1].init_bytes = 26ull << 20;
    bufs[1].cur_bytes[0] = 0;  // 0 physical VRAM committed at startup
    bufs[1].kind = SlotBufKind::VmmDevice;

    bufs[2].dev[0] = kv_dev0.data();
    bufs[2].host[0] = kv_host0.data();
    bufs[2].bytes = kKvMax;
    bufs[2].init_bytes = kKvInit;
    bufs[2].cur_bytes[0] = kKvInit;
    bufs[2].kind = SlotBufKind::SteppedHost;

    // span_bytes prevents stepped slot 0 from aliasing unrelated addresses beyond cur_bytes[0]
    std::array<uint8_t, 64> stepped_mem{};
    std::vector<SlotBuf> span_bufs(1);
    span_bufs[0].dev[0] = stepped_mem.data();
    span_bufs[0].host[0] = stepped_mem.data();
    span_bufs[0].bytes = 64;
    span_bufs[0].cur_bytes[0] = 32;
    span_bufs[0].kind = SlotBufKind::SteppedHost;
    EXPECT(find_slot_dev_ptr(span_bufs, 0, stepped_mem.data() + 31).found());
    EXPECT(!find_slot_dev_ptr(span_bufs, 0, stepped_mem.data() + 32).found());
    EXPECT(find_slot_host_ptr(span_bufs, 0, stepped_mem.data() + 31).found());
    EXPECT(!find_slot_host_ptr(span_bufs, 0, stepped_mem.data() + 32).found());

    EXPECT(bufs[2].span_bytes(0) == kKvInit);
    EXPECT(bufs[1].span_bytes(0) == kPoolMax);
    EXPECT(bufs[0].span_bytes(0) == kState);

    // Initial vs full per-slot VRAM and pinned RAM math
    EXPECT(slot_vram_bytes(bufs) == kState + kPoolMax);
    EXPECT(slot_init_vram_bytes(bufs) == kState);
    EXPECT(slot_pin_bytes(bufs, kState) == kState + kKvMax);
    EXPECT(slot_init_pin_bytes(bufs, kState) == kState + kKvInit);

    // 4-slot lazy table (slot 0 active, slots 1..3 Cold)
    SlotTable table;
    table.init(4, true);
    // Cold slots defer 3 * (state + kv_init) initial pinned bytes (16x smaller KV than full!)
    EXPECT(cold_slot_pin_bytes(bufs, table, kState) == 3 * (kState + kKvInit));
    // Full GTT growth headroom covers slot 0's (kKvMax - kKvInit) + 3 cold slots' full ceiling
    EXPECT(deferred_pin_bytes(bufs, table, kState) == (kKvMax - kKvInit) + 3 * (kState + kKvMax));
    // Deferred VRAM covers slot 0's uncommitted VMM pool + what 3 cold slots commit when they start (their state)
    EXPECT(deferred_vram_bytes(bufs, table) == kPoolMax + 3 * kState);

    // After slot 0 commits 26 MiB of VMM pool and grows RAM KV to 2x init
    bufs[1].cur_bytes[0] = 26ull << 20;
    bufs[2].cur_bytes[0] = 2 * kKvInit;
    EXPECT(deferred_vram_bytes(bufs, table) == (kPoolMax - (26ull << 20)) + 3 * kState);
    EXPECT(deferred_pin_bytes(bufs, table, kState) == (kKvMax - 2 * kKvInit) + 3 * (kState + kKvMax));
}

void test_live_kv_pos() {
    // Baseline and negative/zero clamping
    EXPECT(live_kv_pos({}) == 0);
    EXPECT(live_kv_pos({-10, 0, false, false, 0, 0}) == 0);
    EXPECT(live_kv_pos({128, 0, false, false, 0, 0}) == 128);

    // Snapshot position counts only when snap_valid is true
    EXPECT(live_kv_pos({128, 512, false, false, 0, 0}) == 128);
    EXPECT(live_kv_pos({128, 512, true, false, 0, 0}) == 512);
    EXPECT(live_kv_pos({512, 128, true, false, 0, 0}) == 512);
    EXPECT(live_kv_pos({0, -5, true, false, 0, 0}) == 0);

    // MTP head range counts only when mtp_active && mtp_nb > 0 && mtp_pos >= 0
    EXPECT(live_kv_pos({16381, 0, false, false, 16383, 1}) == 16381);  // MTP off
    EXPECT(live_kv_pos({16381, 0, false, true, 16383, 0}) == 16381);   // stale mtp_pos after reset/load (nb == 0)
    EXPECT(live_kv_pos({16381, 0, false, true, 16383, -2}) == 16381);  // negative nb ignored
    EXPECT(live_kv_pos({16381, 0, false, true, -1, 4}) == 16381);      // negative mtp_pos ignored

    // Active MTP draft crossing a 16384 growth boundary: pos=16381, mtp_fill+mtp_step wrote up to 16384
    EXPECT(live_kv_pos({16381, 0, false, true, 16383, 1}) == 16384);
    EXPECT(live_kv_pos({16380, 0, false, true, 16380, 4}) == 16384);
    // Multi-row MTP pass behind pos still keeps pos
    EXPECT(live_kv_pos({16384, 0, false, true, 100, 4}) == 16384);
    // Zero pos with active MTP fill at pos 0 preserves row 0
    EXPECT(live_kv_pos({0, 0, false, true, 0, 1}) == 1);

    // Combined snapshot + MTP: highest of all three wins
    EXPECT(live_kv_pos({16381, 20000, true, true, 16383, 1}) == 20000);
    EXPECT(live_kv_pos({16381, 12000, true, true, 16383, 1}) == 16384);
    EXPECT(live_kv_pos({16381, 20000, false, true, 16383, 1}) == 16384);
}

// A failed grow names the other conversation that holds the most KV memory, never itself and never an empty one
void test_kv_blocker_slot() {
    using tona::backend::kv_blocker_slot;
    EXPECT(kv_blocker_slot({}, 0) == -1);
    EXPECT(kv_blocker_slot({100}, 0) == -1);
    EXPECT(kv_blocker_slot({100, 0}, 0) == -1);
    EXPECT(kv_blocker_slot({100, 40}, 0) == 1);
    EXPECT(kv_blocker_slot({100, 40, 70}, 0) == 2);
    EXPECT(kv_blocker_slot({100, 40, 70}, 2) == 0);
    EXPECT(kv_blocker_slot({0, 0, 5}, 1) == 2);
    EXPECT(kv_blocker_slot({7, 7, 7}, 1) == 0);  // equal holders: the lowest slot
}

// The VRAM a step needs at once: nothing inside the cells held or past the hot cells, else the new cells of all layers
// plus the old plane of one layer
void test_kv_grow_vram_bytes() {
    using tona::backend::kv_grow_vram_bytes;
    using tona::backend::KvGrowTerms;
    constexpr int64_t kMax = 1 << 20, kStep = 16384;
    const auto terms = [&](int64_t cur, int64_t hot) { return KvGrowTerms{cur, hot, kMax, kStep, 10, 3, 5}; };
    EXPECT(kv_grow_vram_bytes(terms(kStep, kMax), 100) == 0);         // inside the cells held
    EXPECT(kv_grow_vram_bytes(terms(kStep, kMax), kStep) == 0);       // exactly the cells held
    EXPECT(kv_grow_vram_bytes(terms(kStep, kStep), kStep + 1) == 0);  // all hot cells held already
    // one step doubles to 32768 cells: 10 layers x 16384 new cells x 8 bytes, plus one old K plane of 16384 x 5
    EXPECT(kv_grow_vram_bytes(terms(kStep, kMax), kStep + 1) == 10 * 16384 * 8 + 16384 * 5);
    EXPECT(kv_grow_vram_bytes(terms(0, kMax), 10) == size_t{10} * 16384 * 8);  // the first step, nothing old
    // a hot limit of 20000 cuts the new cells to 20000 - 16384
    EXPECT(kv_grow_vram_bytes(terms(kStep, 20000), kStep + 1) == 10 * (20000 - 16384) * 8 + 16384 * 5);
    // a slot that holds nothing: the first step in full, then the growth with one old plane beside the new ones
    EXPECT(kv_grow_vram_bytes(terms(0, kMax), 10) == size_t{10} * 16384 * 8);  // inside the first step: just that step
    EXPECT(kv_grow_vram_bytes(terms(0, kMax), 100000) ==                       // 131072 cells for a snapshot of 100K
           10 * 16384 * 8 + 10 * (131072 - 16384) * 8 + 16384 * 5);
    // the room is taken: free VRAM below that does not fit, after the release (free grows) it does
    const size_t need = kv_grow_vram_bytes(terms(0, kMax), 100000);
    const size_t free_taken = need / 2, free_released = need + (size_t{1} << 20);
    int asked = 0;
    EXPECT(!tona::backend::kv_bytes_fit(need, [&] { return ++asked, free_taken; }));
    EXPECT(tona::backend::kv_bytes_fit(need, [&] { return ++asked, free_released; }));
    EXPECT(asked == 2);
    const bool zero_fits = tona::backend::kv_bytes_fit(0, [&] {
        ++asked;
        return size_t{0};
    });
    EXPECT(zero_fits && asked == 2);  // nothing needed: no call
    EXPECT(kv_grow_vram_bytes(terms(0, 20000), 100000) == 10 * 16384 * 8 + 10 * (20000 - 16384) * 8 + 16384 * 5);
    EXPECT(kv_grow_vram_bytes(terms(kMax, kMax), 5 * kMax) == 0);  // past max counts as max
}

}  // namespace

int main() {
    test_geometric_step_sizing();
    test_kv_geometry_all_architectures();
    test_prefix_copy_preserves_multilayer_kv_and_pool();
    test_vmm_arena_tail_commit();
    test_vmm_arena_budget_and_release();
    test_vmm_arena_abort_and_never_remap();
    test_vmm_arena_va_exhaustion();
    test_stepped_and_vmm_slot_accounting();
    test_live_kv_pos();
    test_kv_blocker_slot();
    test_kv_grow_vram_bytes();
    return tona::test::finish("kv_dynamic");
}
