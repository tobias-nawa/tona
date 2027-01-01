// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host invariants for HIP megakernel programs and prefill buffer geometry, shared by runtime code and CPU unit
// tests without requiring HIP headers (tests/test_mega_invariants.cpp).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#ifdef __HIPCC__
#define TONA_MEGA_HD __host__ __device__
#else
#define TONA_MEGA_HD
#endif

namespace tona::gpu {

// Matches BAR_DONE (256 words in mega_ops.h) and mtp_pick_merge (THREADS >= 256 in mega_op_mtp.h).
inline constexpr int kMegaMaxBlocks = 256;

// Fixed megakernel buffer capacities shared between device code (mega_types.h / mega_ops.h) and host shape validators.
inline constexpr int kMegaUmax = 128;       // union of routed experts per layer and pass (>= n_expert_used * BMAX)
inline constexpr int kMegaMaxCells = 4096;  // selected KV cells per token (top-k blocks + tail or sinks + recent)
inline constexpr int kMegaRawRing = 16;     // raw indexer key ring slots per QSA layer
inline constexpr int kMegaDnHeadDim = 128;  // DeltaNet head dimension (DS)
inline constexpr int kMegaPrefillEb = 8;    // prefill w16 scratch capacity in experts (3 * EB * expert_ff * d)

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

// OP_SANDWICH_NORM (p[0]=R, p[1]=y, p[3]=w_next, p[4]=Rout) and OP_COMBINE_NORM (p[0]=R, p[1]=y, p[3]=Rout, p[4]=w)
// share the same per-block scale reduction without a grid barrier before writing Rout.
inline bool sandwich_norm_has_war_race(const void* R, const void* y, const void* w_next, const void* Rout) {
    return res_norm_has_war_race(R, y, w_next, Rout);
}

// OP_NORM computes per-block RMS scales over x before writing out without a grid barrier.
inline bool norm_has_war_race(const void* x, const void* out) { return out != nullptr && out == x; }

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

// Bounded top-k count for std::partial_sort / std::find slices over expert lists smaller than the nominal cap.
inline int clamp_topk(int k, size_t n) {
    return k <= 0 ? 0 : static_cast<int>(std::min<size_t>(static_cast<size_t>(k), n));
}

// Accumulate per-expert vote counts and max cleaned logit over the top `max_k` predicted experts of each token row.
template <class RowFn, class CleanFn>
inline void vote_predicted_rows(int nb, int max_k, RowFn&& row_fn, CleanFn&& clean_fn, std::vector<int>& cnt,
                                std::vector<float>& best) {
    const int top = clamp_topk(max_k, cnt.size());
    if (top <= 0) return;
    std::vector<int> ix(cnt.size());
    for (int b = 0; b < nb; b++) {
        const float* r = row_fn(b);
        std::iota(ix.begin(), ix.end(), 0);
        const auto v = [&](int a) { return clean_fn(r[a]); };
        std::partial_sort(ix.begin(), ix.begin() + top, ix.end(), [&](int a, int c) { return v(a) > v(c); });
        for (int k = 0; k < top; k++) cnt[ix[k]]++, best[ix[k]] = std::max(best[ix[k]], v(ix[k]));
    }
}

// Allocated host staging slots for expert misses and chunk-by-chunk prefill, and the resulting prefill batch cap.
inline size_t mega_staging_slots(int n_expert_used, int bmax, int umax) {
    if (n_expert_used <= 0 || bmax <= 0 || umax <= 0) return 0u;
    return std::min<size_t>(static_cast<size_t>(umax), static_cast<size_t>(n_expert_used) * static_cast<size_t>(bmax));
}

inline int prefill_moe_batch_limit(int max_batch, size_t w16_bytes, size_t slot_bytes, size_t staging_slots) {
    if (max_batch <= 0 || slot_bytes == 0 || staging_slots == 0) return 0;
    const size_t w16_cap = w16_bytes / (2u * slot_bytes);
    return static_cast<int>(std::min<size_t>({static_cast<size_t>(max_batch), w16_cap, staging_slots}));
}

// Prefill w16 scratch capacity in FP16 elements: holds 3 * kMegaPrefillEb * expert_ff * d for MoE expert staging,
// and at least max(max_in, d) elements so every dense projection and the LM head fit at least one full row without
// overflowing w16 or collapsing slice height to zero.
inline constexpr size_t prefill_w16_elems(size_t expert_ff, size_t d, size_t max_in) {
    const size_t expert_elems = size_t{3} * static_cast<size_t>(kMegaPrefillEb) * expert_ff * d;
    const size_t min_row = max_in > d ? max_in : d;
    return expert_elems > min_row ? expert_elems : min_row;
}

// Maximum rows of width `in` that fit in `cap_elems`, aligned down to 128 when at least 128 rows fit.
// Returns 0 when in == 0 or even a single row exceeds cap_elems; otherwise returns per in [1, cap_elems / in].
inline constexpr size_t prefill_slice_rows(size_t cap_elems, size_t in) {
    if (in == 0u) return 0u;
    const size_t q = cap_elems / in;
    return q >= 128u ? (q / 128u) * 128u : q;
}

// Per-pass mailbox sequence stride: power of 2 >= max(64, n_layer + 4) so layer handshakes [1..n_layer], bypass done
// (n_layer + 1), yield (stride - 2), and abort (stride - 1) never collide across passes or wrap onto 0.
TONA_MEGA_HD constexpr uint32_t mega_pass_seq_stride(uint32_t n_layer) {
    const uint32_t need = n_layer + 4u;
    uint32_t s = 64u;
    while (s < need && s < (1u << 30)) s <<= 1;
    return s;
}

TONA_MEGA_HD constexpr uint32_t mega_effective_seq_stride(uint32_t seq_stride, int32_t n_moe) {
    return seq_stride != 0u ? seq_stride : mega_pass_seq_stride(n_moe > 0 ? static_cast<uint32_t>(n_moe) : 0u);
}

TONA_MEGA_HD constexpr uint32_t mega_yield_tag(uint64_t seq, uint32_t stride) {
    return static_cast<uint32_t>(seq + stride - 2u);
}

TONA_MEGA_HD constexpr uint32_t mega_abort_tag(uint64_t seq, uint32_t stride) {
    return static_cast<uint32_t>(seq + stride - 1u);
}

// Row-aligned Q8_0 repacking requires non-empty dims with inner row length dims[0] a positive multiple of 32 so
// 32-element Q8_0 blocks never straddle across rows.
inline bool mega_upload_q8_0_dims_ok(const std::vector<uint64_t>& dims) {
    if (dims.empty() || dims[0] == 0u || (dims[0] % 32u) != 0u) return false;
    for (size_t i = 1; i < dims.size(); i++) {
        if (dims[i] == 0u) return false;
    }
    return true;
}

struct MoeCarveDims {
    int d = 0;
    int ff = 0;
    int sff = 0;
    int ne = 0;
    int max_e = 0;
    int lat = 0;
    bool gu_fused = false;  // gate and up run with the SwiGLU in the epilogue: no f32 G and U buffers
};

struct MoeCarveElems {
    size_t rl = 0;
    size_t sel = 0;
    size_t sw = 0;
    size_t rowmap = 0;
    size_t xg = 0;
    size_t G = 0;
    size_t U = 0;
    size_t A16 = 0;
    size_t O = 0;
    size_t sg = 0;
    size_t su = 0;
    size_t sa16 = 0;
    size_t sho = 0;
    size_t shi = 0;
};

// Element counts carved for one MoE prefill chunk of C tokens (carve_moe in runtime/prefill/prefill_plan.cpp).
// Latent MoE (nemotron_h) stages lat_down(x) into b.G (float) and b.A16 (f16) for C * lat elements, and scatters
// expert inputs/outputs of width lat into b.xg (f16) and b.O (float) for C * ne * lat elements, so sizing with
// std::max prevents overflow even when lat > ne * ff or lat > d.
inline MoeCarveElems moe_carve_elems(const MoeCarveDims& D, int C) {
    const size_t c = static_cast<size_t>(std::max(0, C));
    const size_t d = static_cast<size_t>(std::max(0, D.d));
    const size_t ff = static_cast<size_t>(std::max(0, D.ff));
    const size_t sff = static_cast<size_t>(std::max(0, D.sff));
    const size_t ne = static_cast<size_t>(std::max(0, D.ne));
    const size_t max_e = static_cast<size_t>(std::max(0, D.max_e));
    const size_t lat = static_cast<size_t>(std::max(0, D.lat));
    const size_t exp_w = std::max(d, lat);
    const size_t ff_or_lat = std::max(c * ne * ff, c * lat);
    return {
        c * max_e,
        c * ne,
        c * ne,
        c * ne,
        std::max(c * ne * exp_w, c * lat),
        D.gu_fused ? 0 : ff_or_lat,
        D.gu_fused ? 0 : c * ne * ff,
        ff_or_lat,
        c * ne * exp_w,
        c * sff,
        c * sff,
        c * sff,
        c * d,
        c,
    };
}

}  // namespace tona::gpu

#undef TONA_MEGA_HD
