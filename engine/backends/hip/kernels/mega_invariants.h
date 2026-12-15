// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host invariants for HIP megakernel programs and prefill buffer geometry, shared by runtime code and CPU unit
// tests without requiring HIP headers (tests/test_mega_invariants.cpp).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace tona::gpu {

// Matches BAR_DONE (256 words in mega_ops.h) and mtp_pick_merge (THREADS >= 256 in mega_op_mtp.h).
inline constexpr int kMegaMaxBlocks = 256;

inline int clamp_mega_blocks(int blocks) { return std::clamp(blocks, 1, kMegaMaxBlocks); }

// Partial pick buffer stride in floats for OP_MTP_PICK: 3 floats per block across the widest launch grid.
inline size_t mtp_pick_part_floats(int b0, int b1, int b2) {
    return 3u * static_cast<size_t>(std::max({b0, b1, b2, 1}));
}

// OP_RES_NORM computes per-block RMS scales via lds_sync() only (not a grid-wide barrier), so Rout must not alias R
// when both y and w are non-null (fast blocks would overwrite R while slower blocks still read it).
inline bool res_norm_has_war_race(const void* R, const void* y, const void* w, const void* Rout) {
    return Rout != nullptr && Rout == R && y != nullptr && w != nullptr;
}

// Stage-1 Kolibri 1.1 prefill pool_mask geometry for a PrefillRun group reaching position `group_end`.
inline int kolibri_pf_pool_max_blk(int64_t group_end, int pblk) { return static_cast<int>(group_end / pblk) + 1; }

inline size_t kolibri_pf_pool_mask_bytes(bool layered, int group_n, int chunk_size, int max_blk) {
    const size_t toks = static_cast<size_t>(layered ? group_n : chunk_size);
    return toks * static_cast<size_t>(max_blk);
}

inline size_t kolibri_pf_pool_mask_offset(bool layered, int chunk_idx, int chunk_size, int max_blk) {
    if (!layered) return 0u;
    return static_cast<size_t>(chunk_idx) * static_cast<size_t>(chunk_size) * static_cast<size_t>(max_blk);
}

// Whether a megakernel pass needs the M-RoPE variant: multi-sequence passes (nseq > 0) inspect every active slot
// (snb[s] > 0) across 0..smax-1 rather than 0..nseq-1, since active slot indices can be sparse (e.g. {0, 2}).
inline bool pass_has_mrope_delta(int32_t nseq, int64_t rdelta, const int32_t* snb, const int64_t* srdelta, int smax) {
    if (nseq > 0) {
        for (int s = 0; s < smax; s++) {
            if (snb[s] > 0 && srdelta[s] != 0) return true;
        }
        return false;
    }
    return rdelta != 0;
}

// Target buffers updated in lockstep when GPU bypass falls back to host slot assignment on misses.
struct BypassMapTarget {
    int32_t* host_row = nullptr;
    size_t max_experts = 0;
    int16_t* map_exp = nullptr;
    int32_t* map_slot = nullptr;
};

// Patches both the device-bound mailbox arrays (map_exp/map_slot) and the host mirror row (slot_map_host_) so a later
// promote_bypass_misses() bulk upload never reverts evicted experts back to reassigned slots.
template <class MissRange, class OwnerMap, class FallbackFn>
inline int apply_bypass_slot_evictions(const MissRange& miss, OwnerMap& owner, BypassMapTarget dst,
                                       FallbackFn&& fallback_slot) {
    int mn = 0;
    for (const auto& [e, s] : miss) {
        (void)e;
        const auto it = owner.find(s);
        if (it == owner.end()) continue;
        const int old_e = it->second;
        const int32_t fb = fallback_slot(old_e);
        dst.map_exp[mn] = static_cast<int16_t>(old_e);
        dst.map_slot[mn] = fb;
        mn++;
        if (dst.host_row && old_e >= 0 && static_cast<size_t>(old_e) < dst.max_experts) dst.host_row[old_e] = fb;
    }
    for (const auto& [e, s] : miss) {
        owner[s] = e;
        dst.map_exp[mn] = static_cast<int16_t>(e);
        dst.map_slot[mn] = s;
        mn++;
        if (dst.host_row && e >= 0 && static_cast<size_t>(e) < dst.max_experts) dst.host_row[e] = s;
    }
    return mn;
}

// op_route LDS layout (mega_op_moe.h): ROUTE_PER = 16 values per lane across WAVE = 32 lanes (u_of[512] at
// sm+256..768) and top/tw [BMAX][16] at sm+0..256.
inline constexpr int kMegaRouteMaxExperts = 512;
inline constexpr int kMegaRouteMaxK = 16;

inline bool mega_route_shape_ok(int64_t n_expert, int64_t n_used, int bmax, int umax) {
    return n_expert > 0 && n_expert <= kMegaRouteMaxExperts && n_used > 0 && n_used <= kMegaRouteMaxK &&
           n_used <= n_expert && n_used * bmax <= umax;
}

// Action Mega::load_state() takes for dring_bufs_ based on whether the active restore point has a valid drafter ring.
enum class DringLoadAction { None, RestoreFromSnap, ZeroVram };

inline DringLoadAction dring_load_action(bool has_dring_bufs, bool snap_dring_valid, bool has_snap_buf) {
    if (!has_dring_bufs) return DringLoadAction::None;
    return (snap_dring_valid && has_snap_buf) ? DringLoadAction::RestoreFromSnap : DringLoadAction::ZeroVram;
}

inline size_t dring_stash_bytes(bool snap_dring_valid, bool has_snap_buf, size_t dring_bytes) {
    return (snap_dring_valid && has_snap_buf) ? dring_bytes : 0u;
}

}  // namespace tona::gpu
