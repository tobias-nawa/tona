// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for HIP megakernel invariants (#944):
//   1. OP_RES_NORM cross-block WAR race guard (rejects Rout == R when y && w are both set)
//   2. kblocks_ clamp to [1, 256] and dynamic OP_MTP_PICK ppart sizing for >64-block GPUs
//   3. Kolibri 1.1 Stage-1 prefill pool_mask sizing and per-chunk offsets in chunked and layered modes
#include <climits>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backends/hip/kernels/mega_invariants.h"

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        fails++;
    }
}

void test_res_norm_war_guard() {
    using tona::gpu::res_norm_has_war_race;
    float r_buf[4]{}, r_alt[4]{}, y_buf[4]{}, w_buf[4]{};
    // Aliased Rout == R with both y and w triggers cross-block WAR race
    check(res_norm_has_war_race(r_buf, y_buf, w_buf, r_buf), "rejects in-place Rout==R when y and w are set");
    // Double-buffered Rout != R is safe
    check(!res_norm_has_war_race(r_buf, y_buf, w_buf, r_alt), "accepts double-buffered Rout!=R");
    // In-place without norm (w == nullptr) has no cross-block read
    check(!res_norm_has_war_race(r_buf, y_buf, nullptr, r_buf), "accepts in-place add without norm");
    // Embedding norm / copy (y == nullptr) does not mutate R
    check(!res_norm_has_war_race(r_buf, nullptr, w_buf, r_buf), "accepts y==nullptr");
    check(!res_norm_has_war_race(r_buf, nullptr, nullptr, r_alt), "accepts copy mode");
    // Norm only (Rout == nullptr) does not write R
    check(!res_norm_has_war_race(r_buf, y_buf, w_buf, nullptr), "accepts Rout==nullptr");
}

void test_mega_blocks_and_ppart() {
    using tona::gpu::clamp_mega_blocks;
    using tona::gpu::kMegaMaxBlocks;
    using tona::gpu::mtp_pick_part_floats;

    check(kMegaMaxBlocks == 256, "kMegaMaxBlocks matches BAR_DONE and THREADS");
    check(clamp_mega_blocks(-4) == 1, "clamps negative blocks to 1");
    check(clamp_mega_blocks(0) == 1, "clamps zero blocks to 1");
    check(clamp_mega_blocks(32) == 32, "preserves 32 blocks (RX 9060 XT)");
    check(clamp_mega_blocks(64) == 64, "preserves 64 blocks (RX 9070 XT)");
    check(clamp_mega_blocks(92) == 92, "preserves 92 blocks (RX 7900 XTX)");
    check(clamp_mega_blocks(256) == 256, "preserves 256 blocks");
    check(clamp_mega_blocks(384) == 256, "clamps >256 blocks to 256");

    check(mtp_pick_part_floats(32, 32, 32) == 96u, "ppart stride for 32 blocks");
    check(mtp_pick_part_floats(92, 92, 92) == 276u, "ppart stride for 92 blocks (>64)");
    check(mtp_pick_part_floats(32, 96, 64) == 288u, "ppart stride uses max across all 3 kernel widths");
    check(mtp_pick_part_floats(256, 256, 256) == 768u, "ppart stride for max 256 blocks");
    check(mtp_pick_part_floats(0, 0, 0) == 3u, "ppart stride floors at 1 block");
}

void test_kolibri_pool_mask_layout() {
    using tona::gpu::kolibri_pf_pool_mask_bytes;
    using tona::gpu::kolibri_pf_pool_mask_offset;
    using tona::gpu::kolibri_pf_pool_max_blk;

    // 20,000 tokens with pblk=16 -> n_full = 1250, n_blk = 1251
    const int max_blk = kolibri_pf_pool_max_blk(20000, 16);
    check(max_blk == 1251, "max_blk covers partial trailing block");

    // Chunk-by-chunk mode: only one chunk C is live across layers; offset is always 0
    const size_t chunk_bytes = kolibri_pf_pool_mask_bytes(false, 20000, 4096, max_blk);
    check(chunk_bytes == 4096u * 1251u, "chunked mode allocates C * max_blk");
    check(kolibri_pf_pool_mask_offset(false, 0, 4096, max_blk) == 0u, "chunked offset j=0 is 0");
    check(kolibri_pf_pool_mask_offset(false, 3, 4096, max_blk) == 0u, "chunked offset j=3 is 0");

    // Layered mode: all nsub chunks in a group persist simultaneously without overlapping
    const int group_n = 10000, C = 4096;
    const size_t lay_bytes = kolibri_pf_pool_mask_bytes(true, group_n, C, max_blk);
    check(lay_bytes == 10000u * 1251u, "layered mode allocates group_n * max_blk");
    for (int j = 0; j < 3; j++) {
        const int nj = j < 2 ? C : (group_n - 2 * C);
        const size_t off = kolibri_pf_pool_mask_offset(true, j, C, max_blk);
        const size_t end = off + static_cast<size_t>(nj) * static_cast<size_t>(max_blk);
        check(end <= lay_bytes, "layered chunk slice fits inside allocation");
        if (j > 0) {
            const size_t prev_end =
                kolibri_pf_pool_mask_offset(true, j - 1, C, max_blk) + static_cast<size_t>(C) * max_blk;
            check(off == prev_end, "layered chunk slices are contiguous and non-overlapping");
        }
    }
}

void test_pass_has_mrope_delta() {
    using tona::gpu::pass_has_mrope_delta;
    int32_t snb[4] = {};
    int64_t srdelta[4] = {};

    // Single-sequence passes (nseq == 0) inspect rdelta only, ignoring stale srdelta entries.
    srdelta[2] = 42;
    check(!pass_has_mrope_delta(0, 0, snb, srdelta, 4), "single-seq text ignores stale srdelta");
    check(pass_has_mrope_delta(0, -16, snb, srdelta, 4), "single-seq image detects non-zero rdelta");

    // Multi-sequence passes (nseq == 2) with sparse active slots {0, 2}: slot 2 has an image delta.
    snb[0] = 1;
    snb[1] = 0;
    snb[2] = 2;
    srdelta[0] = 0;
    srdelta[1] = 0;
    srdelta[2] = -24;
    check(pass_has_mrope_delta(2, 0, snb, srdelta, 4), "multi-seq sparse slots {0, 2} detects slot 2 M-RoPE delta");

    // Inactive slot 1 with a stale non-zero srdelta must NOT trigger M-RoPE when active slots have zero delta.
    srdelta[1] = 99;
    srdelta[2] = 0;
    check(!pass_has_mrope_delta(2, 55, snb, srdelta, 4), "multi-seq ignores stale rdelta and inactive slot srdelta");
}

void test_bypass_slot_evictions_sync() {
    using tona::gpu::apply_bypass_slot_evictions;
    // Layer with 8 experts and 2 VRAM slots initially holding experts 1 (slot 0) and 3 (slot 1).
    constexpr size_t kMaxE = 8;
    std::vector<int32_t> host_row(kMaxE, INT32_MIN);
    std::vector<int32_t> dev_row(kMaxE, INT32_MIN);
    host_row[1] = dev_row[1] = 0;
    host_row[3] = dev_row[3] = 1;
    host_row[5] = dev_row[5] = 100;  // pinned direct-bypass fallback slot
    std::unordered_map<int, int> owner{{0, 1}, {1, 3}};

    // Host fallback evicts slot 0 (expert 1 -> unpinned INT32_MIN) and slot 1 (expert 3 -> pinned 101), installing
    // 5, 6.
    const std::vector<std::pair<int, int>> miss{{5, 0}, {6, 1}};
    int16_t map_exp[8]{};
    int32_t map_slot[8]{};
    const int mn = apply_bypass_slot_evictions(miss, owner, {host_row.data(), kMaxE, map_exp, map_slot},
                                               [](int old_e) -> int32_t { return old_e == 3 ? 101 : INT32_MIN; });

    check(mn == 4, "emits 2 evictions followed by 2 installs");
    // Simulate device-side incremental patch on dev_row.
    for (int i = 0; i < mn; i++) dev_row[static_cast<size_t>(map_exp[i])] = map_slot[i];

    // Host mirror and device map must match identically so a subsequent promote_bypass_misses() upload never reverts.
    check(host_row == dev_row, "host slot_map_host_ stays identical to patched slot_map_dev_");
    check(host_row[1] == INT32_MIN && host_row[3] == 101, "evicted experts reverted to fallback slots");
    check(host_row[5] == 0 && host_row[6] == 1, "newly installed experts mapped to assigned slots");
    check(owner[0] == 5 && owner[1] == 6, "slot_owner_ updated to newly installed experts");

    // Null host_row (e.g. empty slot_map_host_) still updates owner and mailbox arrays safely.
    const std::vector<std::pair<int, int>> miss2{{7, 0}};
    const int mn2 = apply_bypass_slot_evictions(miss2, owner, {nullptr, 0, map_exp, map_slot},
                                                [](int) -> int32_t { return INT32_MIN; });
    check(
        mn2 == 2 && map_exp[0] == 5 && map_slot[0] == INT32_MIN && map_exp[1] == 7 && map_slot[1] == 0 && owner[0] == 7,
        "handles null host_row safely");
}

void test_mega_route_shape_checks() {
    using tona::gpu::kMegaRouteMaxExperts;
    using tona::gpu::kMegaRouteMaxK;
    using tona::gpu::mega_route_shape_ok;

    constexpr int kBmax = 8, kUmax = 128;
    check(kMegaRouteMaxExperts == 512 && kMegaRouteMaxK == 16, "route limits match RouteLds layout");
    // Valid shapes: E < 32, unaligned E, and maximum RouteLds bounds
    check(mega_route_shape_ok(1, 1, kBmax, kUmax), "accepts E=1 K=1");
    check(mega_route_shape_ok(16, 4, kBmax, kUmax), "accepts E<32");
    check(mega_route_shape_ok(40, 8, kBmax, kUmax), "accepts unaligned E%32!=0");
    check(mega_route_shape_ok(256, 8, kBmax, kUmax), "accepts stock 256/8");
    check(mega_route_shape_ok(512, 16, kBmax, kUmax), "accepts max E=512 K=16");
    // Invalid shapes that previously slipped past the stale SM_FLOATS formula or would overflow RouteLds
    check(!mega_route_shape_ok(0, 1, kBmax, kUmax), "rejects E=0");
    check(!mega_route_shape_ok(513, 8, kBmax, kUmax), "rejects E>512 (u_of LDS overflow)");
    check(!mega_route_shape_ok(1024, 8, kBmax, kUmax), "rejects E=1024");
    check(!mega_route_shape_ok(64, 0, kBmax, kUmax), "rejects K=0");
    check(!mega_route_shape_ok(64, 17, kBmax, kUmax), "rejects K>16 (top/tw LDS overflow)");
    check(!mega_route_shape_ok(4, 8, kBmax, kUmax), "rejects K>E");
    check(!mega_route_shape_ok(64, 9, kBmax, 64), "rejects K*BMAX>UMAX");
}

void test_dring_snap_policy() {
    using tona::gpu::dring_load_action;
    using tona::gpu::dring_stash_bytes;
    using tona::gpu::DringLoadAction;

    constexpr size_t kRingBytes = 4096;
    // Backend without a drafter ring never copies or zeros dring buffers
    check(dring_load_action(false, false, false) == DringLoadAction::None, "no dring bufs: none");
    check(dring_load_action(false, true, true) == DringLoadAction::None, "no dring bufs ignores flags");
    check(dring_stash_bytes(false, false, 0) == 0u, "no dring bufs stashes 0 bytes");

    // Backend with a drafter ring before any save_state (snap_dring_ unallocated): zero VRAM, stash 0
    check(dring_load_action(true, false, false) == DringLoadAction::ZeroVram, "unallocated snap zeroes VRAM");
    check(dring_stash_bytes(false, false, kRingBytes) == 0u, "unallocated snap stashes 0");

    // After save_state() or unstash() with non-empty dring: restore from snap and export dring_bytes
    check(dring_load_action(true, true, true) == DringLoadAction::RestoreFromSnap, "valid snap restores H2D");
    check(dring_stash_bytes(true, true, kRingBytes) == kRingBytes, "valid snap exports ring bytes");

    // Cross-session stale snap_dring_ (allocated from prior session, invalidated by reset or empty-dring unstash):
    // must zero VRAM and export 0 bytes instead of leaking stale drafter ring data.
    check(dring_load_action(true, false, true) == DringLoadAction::ZeroVram, "stale allocated snap zeroes VRAM");
    check(dring_stash_bytes(false, true, kRingBytes) == 0u, "stale allocated snap exports 0 bytes");
}

}  // namespace

int main() {
    test_res_norm_war_guard();
    test_mega_blocks_and_ppart();
    test_kolibri_pool_mask_layout();
    test_pass_has_mrope_delta();
    test_bypass_slot_evictions_sync();
    test_mega_route_shape_checks();
    test_dring_snap_policy();
    std::printf("test_mega_invariants: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
