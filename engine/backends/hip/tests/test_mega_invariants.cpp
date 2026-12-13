// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for HIP megakernel invariants (#944):
//   1. OP_RES_NORM cross-block WAR race guard (rejects Rout == R when y && w are both set)
//   2. kblocks_ clamp to [1, 256] and dynamic OP_MTP_PICK ppart sizing for >64-block GPUs
//   3. Kolibri 1.1 Stage-1 prefill pool_mask sizing and per-chunk offsets in chunked and layered modes
#include <cstdint>
#include <cstdio>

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

}  // namespace

int main() {
    test_res_norm_war_guard();
    test_mega_blocks_and_ppart();
    test_kolibri_pool_mask_layout();
    std::printf("test_mega_invariants: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
