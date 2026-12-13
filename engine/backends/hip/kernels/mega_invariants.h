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

}  // namespace tona::gpu
