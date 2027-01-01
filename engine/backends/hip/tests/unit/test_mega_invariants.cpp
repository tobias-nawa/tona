// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for HIP megakernel invariants (#944):
//   1. OP_RES_NORM cross-block WAR race guard (rejects Rout == R when y && w are both set)
//   2. kblocks_ clamp to [1, 256] and dynamic OP_MTP_PICK ppart sizing for >64-block GPUs
//   3. Kolibri 1.1 Stage-1 prefill pool_mask sizing and per-chunk offsets in chunked and layered modes
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <unordered_set>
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
    using tona::gpu::norm_has_war_race;
    using tona::gpu::res_norm_has_war_race;
    using tona::gpu::sandwich_norm_has_war_race;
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

    // OP_SANDWICH_NORM: p[0]=R, p[1]=y, p[3]=w_next, p[4]=Rout (#1239)
    check(sandwich_norm_has_war_race(r_buf, y_buf, w_buf, r_buf), "sandwich rejects Rout==R when y and w_next are set");
    check(!sandwich_norm_has_war_race(r_buf, y_buf, w_buf, r_alt), "sandwich accepts double-buffered Rout!=R");
    check(!sandwich_norm_has_war_race(r_buf, nullptr, w_buf, r_buf), "sandwich accepts y==nullptr (embedding norm)");
    check(!sandwich_norm_has_war_race(r_buf, y_buf, nullptr, r_buf), "sandwich accepts w_next==nullptr");
    check(!sandwich_norm_has_war_race(r_buf, y_buf, w_buf, nullptr), "sandwich accepts Rout==nullptr");

    // OP_NORM: out must not alias x
    check(norm_has_war_race(r_buf, r_buf), "norm rejects out==x");
    check(!norm_has_war_race(r_buf, r_alt), "norm accepts out!=x");
    check(!norm_has_war_race(r_buf, nullptr), "norm accepts out==nullptr");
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

void test_vote_predicted_small_experts() {
    using tona::gpu::clamp_topk;
    using tona::gpu::vote_predicted_rows;

    check(clamp_topk(16, 0u) == 0, "clamp_topk handles empty list");
    check(clamp_topk(16, 4u) == 4, "clamp_topk clamps 16 to 4 experts");
    check(clamp_topk(32, 12u) == 12, "clamp_topk clamps 32 to 12 experts");
    check(clamp_topk(16, 64u) == 16, "clamp_topk keeps 16 for 64 experts");

    const auto clean = [](float v) { return std::isfinite(v) ? v : -FLT_MAX; };

    // n_expert = 4 (< 16) across 2 tokens with a NaN logit must not go OOB in partial_sort
    const float rows4[2][4] = {{1.0f, 3.0f, NAN, 2.0f}, {4.0f, -1.0f, 0.5f, 2.5f}};
    std::vector<int> cnt4(4, 0);
    std::vector<float> best4(4, -INFINITY);
    vote_predicted_rows(2, 16, [&](int b) { return rows4[b]; }, clean, cnt4, best4);
    check(cnt4[0] == 2 && cnt4[1] == 2 && cnt4[2] == 2 && cnt4[3] == 2, "all 4 experts receive 2 votes");
    check(best4[0] == 4.0f && best4[1] == 3.0f && best4[2] == 0.5f && best4[3] == 2.5f,
          "best logit tracks max finite value per expert");

    // n_expert = 20 (> 16): only the top 16 receive a vote
    std::vector<float> row20(20, 0.0f);
    for (int i = 0; i < 20; i++) row20[static_cast<size_t>(i)] = static_cast<float>(i);
    std::vector<int> cnt20(20, 0);
    std::vector<float> best20(20, -INFINITY);
    vote_predicted_rows(1, 16, [&](int) { return row20.data(); }, clean, cnt20, best20);
    int voted = 0;
    for (int i = 0; i < 20; i++) voted += cnt20[static_cast<size_t>(i)];
    check(voted == 16 && cnt20[0] == 0 && cnt20[3] == 0 && cnt20[4] == 1 && cnt20[19] == 1,
          "top 16 of 20 experts selected");
}

void test_staging_slot_cap() {
    using tona::gpu::mega_staging_slots;
    using tona::gpu::prefill_moe_batch_limit;

    constexpr int kMb = 32, kBmax = 8, kUmax = 128;
    constexpr size_t kSlotBytes = 1024u * 1024u;
    constexpr size_t kLargeW16 = 256u * kSlotBytes;

    // n_expert_used <= 3: staging_ holds ne * BMAX < MB slots, so prefill batch must cap at staging_slots (#1239)
    check(mega_staging_slots(1, kBmax, kUmax) == 8u, "ne=1 allocates 8 staging slots");
    check(mega_staging_slots(2, kBmax, kUmax) == 16u, "ne=2 allocates 16 staging slots");
    check(mega_staging_slots(3, kBmax, kUmax) == 24u, "ne=3 allocates 24 staging slots");
    check(prefill_moe_batch_limit(kMb, kLargeW16, kSlotBytes, mega_staging_slots(1, kBmax, kUmax)) == 8,
          "ne=1 caps prefill batch to 8");
    check(prefill_moe_batch_limit(kMb, kLargeW16, kSlotBytes, mega_staging_slots(2, kBmax, kUmax)) == 16,
          "ne=2 caps prefill batch to 16");
    check(prefill_moe_batch_limit(kMb, kLargeW16, kSlotBytes, mega_staging_slots(3, kBmax, kUmax)) == 24,
          "ne=3 caps prefill batch to 24");

    // n_expert_used >= 4: staging_slots >= MB, so MB and w16 capacity govern
    check(mega_staging_slots(4, kBmax, kUmax) == 32u, "ne=4 allocates 32 staging slots");
    check(mega_staging_slots(24, kBmax, kUmax) == 128u, "ne=24 clamps staging slots to UMAX");
    check(prefill_moe_batch_limit(kMb, kLargeW16, kSlotBytes, mega_staging_slots(8, kBmax, kUmax)) == 32,
          "ne=8 uses full MB=32");
    check(prefill_moe_batch_limit(kMb, 6u * kSlotBytes, kSlotBytes, mega_staging_slots(2, kBmax, kUmax)) == 3,
          "small w16 caps below staging_slots");
}

void test_mailbox_seq_stride() {
    using tona::gpu::mega_abort_tag;
    using tona::gpu::mega_effective_seq_stride;
    using tona::gpu::mega_pass_seq_stride;
    using tona::gpu::mega_yield_tag;

    // <= 60 layers preserves exact legacy stride 64 (yield +62, abort +63)
    check(mega_pass_seq_stride(0u) == 64u, "0 layers uses stride 64");
    check(mega_pass_seq_stride(48u) == 64u, "48 layers uses stride 64");
    check(mega_pass_seq_stride(60u) == 64u, "60 layers uses stride 64");
    check(mega_yield_tag(0u, 64u) == 62u && mega_abort_tag(0u, 64u) == 63u, "stride 64 keeps legacy +62/+63 tags");

    // > 60 layers (including 65 = 64*1 + 1) expands stride so consecutive passes never collide (#1239)
    check(mega_pass_seq_stride(61u) == 128u, "61 layers expands stride to 128");
    check(mega_pass_seq_stride(65u) == 128u, "65 layers expands stride to 128");
    check(mega_pass_seq_stride(124u) == 128u, "124 layers fits in stride 128");
    check(mega_pass_seq_stride(125u) == 256u, "125 layers expands stride to 256");

    // Device fallback matches host stride when seq_stride is explicit or zero
    check(mega_effective_seq_stride(128u, 65) == 128u, "explicit seq_stride used verbatim");
    check(mega_effective_seq_stride(0u, 65) == 128u, "zero seq_stride derives from n_moe=65");
    check(mega_effective_seq_stride(0u, 0) == 64u, "zero seq_stride and n_moe defaults to 64");

    // Verify all tags for n_layer=65 across 3 passes (including 32-bit wrap boundary) are strictly disjoint and
    // non-zero
    const uint32_t nl = 65u, stride = mega_pass_seq_stride(nl);
    std::unordered_set<uint32_t> seen;
    const uint64_t starts[3] = {0ull, stride, 0x100000000ull - stride};
    for (uint64_t seq : starts) {
        for (uint32_t l = 0; l < nl; l++) {
            const uint32_t tag = static_cast<uint32_t>(seq + l + 1u);
            check(tag != 0u && seen.insert(tag).second, "layer seq tag unique and non-zero for n_layer=65");
        }
        const uint32_t done_tag = static_cast<uint32_t>(seq + nl + 1u);
        const uint32_t y_tag = mega_yield_tag(seq, stride);
        const uint32_t a_tag = mega_abort_tag(seq, stride);
        check(done_tag != 0u && seen.insert(done_tag).second, "bypass done tag unique and non-zero");
        check(y_tag != 0u && seen.insert(y_tag).second, "yield tag unique and non-zero");
        check(a_tag != 0u && seen.insert(a_tag).second, "abort tag unique and non-zero");
    }
}

void test_prefill_w16_and_slice_rows() {
    using tona::gpu::kMegaPrefillEb;
    using tona::gpu::prefill_slice_rows;
    using tona::gpu::prefill_w16_elems;

    // Stock model shapes: 3 * EB * expert_ff * d dominates max_in, so zero extra VRAM is allocated.
    const size_t stock_w16 = prefill_w16_elems(512u, 2560u, 10240u);
    check(stock_w16 == size_t{3} * static_cast<size_t>(kMegaPrefillEb) * 512u * 2560u,
          "stock w16 matches 3 * EB * expert_ff * d");
    check(prefill_slice_rows(stock_w16, 10240u) == 3072u, "stock slice aligns to 128 rows");
    check(prefill_slice_rows(stock_w16, 2560u) == 12288u, "stock LM head slice matches 3 * EB * ff");

    // Trigger A: w16 / in < 128 must keep per in [1, cap / in] rather than truncating to 0 (infinite loop).
    const size_t narrow_w16 = prefill_w16_elems(32u, 256u, 4096u);  // 24 * 32 * 256 = 196608; 196608 / 4096 = 48 < 128
    check(narrow_w16 == 196608u, "narrow expert shape keeps expert w16 size");
    const size_t per_f16 = prefill_slice_rows(narrow_w16, 4096u);
    const size_t per_fp8 = prefill_slice_rows(2u * narrow_w16, 4096u);
    check(per_f16 == 48u && per_f16 * 4096u <= narrow_w16, "Trigger A f16 slice is non-zero and fits w16");
    check(per_fp8 == 96u && per_fp8 * 4096u <= 2u * narrow_w16, "Trigger A fp8 slice is non-zero and fits 2 * w16");

    // Boundary behavior around 128 rows: <128 returns exact quotient, >=128 aligns down to a multiple of 128.
    check(prefill_slice_rows(127u * 64u, 64u) == 127u, "127 rows keeps 127");
    check(prefill_slice_rows(128u * 64u, 64u) == 128u, "128 rows keeps 128");
    check(prefill_slice_rows(255u * 64u, 64u) == 128u, "255 rows aligns down to 128");
    check(prefill_slice_rows(256u * 64u, 64u) == 256u, "256 rows keeps 256");

    // Trigger B: dense projection wider than 3 * EB * expert_ff * d grows w16 so at least one row fits without OOB.
    const size_t wide_in = 8192u;
    const size_t wide_w16 = prefill_w16_elems(1u, 128u, wide_in);  // 24 * 1 * 128 = 3072 < 8192
    check(wide_w16 == wide_in, "Trigger B grows w16 to cover widest dense input row");
    const size_t wide_per = prefill_slice_rows(wide_w16, wide_in);
    const size_t wide_per8 = prefill_slice_rows(2u * wide_w16, wide_in);
    check(wide_per == 1u && wide_per * wide_in <= wide_w16, "Trigger B f16 fits 1 row without overflow");
    check(wide_per8 == 2u && wide_per8 * wide_in <= 2u * wide_w16, "Trigger B fp8 fits 2 rows without overflow");

    // Dense-only fallback (expert_ff == 0) still covers max(max_in, d) for dense GEMMs and LM head.
    const size_t dense_w16 = prefill_w16_elems(0u, 2048u, 0u);
    check(dense_w16 == 2048u && prefill_slice_rows(dense_w16, 2048u) == 1u, "expert_ff==0 covers LM head row width d");

    // Zero width or undersized cap reports 0 so checked callers throw instead of looping or overflowing VRAM.
    check(prefill_slice_rows(1024u, 0u) == 0u, "in==0 returns 0");
    check(prefill_slice_rows(1023u, 1024u) == 0u, "cap < in returns 0");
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
    test_vote_predicted_small_experts();
    test_staging_slot_cap();
    test_mailbox_seq_stride();
    test_prefill_w16_and_slice_rows();
    std::printf("test_mega_invariants: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
