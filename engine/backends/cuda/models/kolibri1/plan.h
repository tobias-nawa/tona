// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host-side VRAM/RAM planning and state layout for Kolibri 1.1 (kolibri1) on CUDA.
// Has no CUDA runtime headers so it compiles and is unit-tested under ctest -L unit even with -DTONA_BACKEND_CUDA=OFF.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "backends/cuda/kernels/inkling/ik_gemm_check.h"
#include "backends/cuda/kv/kv_plane_widths.h"
#include "backends/cuda/models/kolibri1/nvfp4_dev.h"
#include "backends/cuda/plan.h"
#include "models/kolibri1/kolibri1.h"

namespace tona::cuda::kolibri {

constexpr size_t kKolibriScratchBytes = 384ull * 1024 * 1024;  // decode + batched prefill scratch + offload staging
constexpr uint32_t kKolibriShapeHeadDim = 128;                 // kernels_sliding.h / kernels_sparse.h s_x[128]
constexpr uint32_t kKolibriShapeMaxGqa = 12;                   // kernels_sliding.h 384-thread (12-warp) block
constexpr uint32_t kKolibriShapeMaxExperts = 512;              // kernels_norm_moe.h 256 threads * 2 items/thread
constexpr uint32_t kKolibriShapeMaxUsed = 32;                  // kernels_norm_moe.h top-k lane limit
constexpr uint32_t kKolibriShapeMaxCells = 2560;               // kernels_sparse.h kKolibriMaxCells
constexpr uint32_t kKolibriMinPoolBlock = 2;  // keeps n_blk = ctx / pool_block + 1 <= max_ctx for scores
// Upper bound on window and pool_block so ring_cap = window + BMAX and raw_cap = pool_block + BMAX fit signed int32.
constexpr uint32_t kKolibriMaxRingDim = static_cast<uint32_t>(std::numeric_limits<int32_t>::max() - backend::BMAX);

inline void kolibri_check_indexer_shapes(const Kolibri1Hparams& h) {
    if (h.window == 0 || h.window > kKolibriMaxRingDim)
        throw std::runtime_error("CUDA kolibri1: window outside [1, INT32_MAX - BMAX]");
    if (h.pool_block < kKolibriMinPoolBlock || h.pool_block > kKolibriMaxRingDim)
        throw std::runtime_error("CUDA kolibri1: pool_block outside [2, INT32_MAX - BMAX]");
    const uint64_t pool_keys = static_cast<uint64_t>(h.pool_blocks) * static_cast<uint64_t>(h.pool_block);
    if (h.pool_blocks == 0 || pool_keys > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw std::runtime_error("CUDA kolibri1: pool_blocks * pool_block must be in [1, INT32_MAX]");
    const uint64_t cells = static_cast<uint64_t>(h.index_topk) + Kolibri1Hparams::N_SINK + Kolibri1Hparams::N_RECENT;
    if (cells > kKolibriShapeMaxCells)
        throw std::runtime_error("CUDA kolibri1: sparse cell budget exceeds kernel limit 2560");
}

inline void kolibri_check_attn_shapes(const Kolibri1Hparams& h) {
    if (h.n_layer == 0 || h.d == 0 || (h.d % 32) != 0)
        throw std::runtime_error("CUDA kolibri1: n_layer and d (multiple of 32) must be positive");
    if (h.head_dim != kKolibriShapeHeadDim) throw std::runtime_error("CUDA kolibri1: head_dim must be 128");
    if (h.n_head == 0 || h.n_head_kv == 0 || (h.n_head % h.n_head_kv) != 0 ||
        (h.n_head / h.n_head_kv) > kKolibriShapeMaxGqa)
        throw std::runtime_error("CUDA kolibri1: invalid attention head counts");
    kolibri_check_indexer_shapes(h);
}

inline void kolibri_check_ffn_moe_shapes(const Kolibri1Hparams& h) {
    if ((h.dense_ff % 32) != 0 || (h.n_dense > 0 && h.dense_ff == 0))
        throw std::runtime_error("CUDA kolibri1: invalid dense_ff");
    if (h.expert_ff == 0 || (h.expert_ff % 32) != 0 || h.shexp_ff == 0 || (h.shexp_ff % 32) != 0)
        throw std::runtime_error("CUDA kolibri1: expert_ff and shexp_ff must be positive multiples of 32");
    if (h.n_expert == 0 || h.n_expert > kKolibriShapeMaxExperts)
        throw std::runtime_error("CUDA kolibri1: n_expert must be in [1, 512]");
    if (h.n_expert_used == 0 || h.n_expert_used > kKolibriShapeMaxUsed || h.n_expert_used > h.n_expert)
        throw std::runtime_error("CUDA kolibri1: n_expert_used must be in [1, min(32, n_expert)]");
}

inline void kolibri_check_shapes(const Kolibri1Hparams& h) {
    kolibri_check_attn_shapes(h);
    kolibri_check_ffn_moe_shapes(h);
}

// Batched Kolibri prefill routes MoE experts through GroupedExperts (ik_expert_gemm), which requires 64-aligned hidden
// and expert widths and quantized types supported by ik_gemm_supported. When false for any MoE layer, KolibriRunner
// skips KolibriPrefillEngine and falls back to chunked decode prefill.
inline bool kolibri_prefill_moe_supported(uint32_t d, uint32_t expert_ff, uint32_t gate_type, uint32_t up_type,
                                          uint32_t down_type) {
    const uint32_t align = static_cast<uint32_t>(kIkGemmShapeBk);
    return d > 0 && (d % align) == 0 && expert_ff > 0 && (expert_ff % align) == 0 && ik_gemm_supported(gate_type) &&
           ik_gemm_supported(up_type) && ik_gemm_supported(down_type);
}

inline bool kolibri_prefill_supported(const Kolibri1Model& m) {
    const Kolibri1Hparams& h = m.hp();
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        if (!h.is_moe(l)) continue;
        const MoeWeights& mw = m.layers()[l].moe;
        if (!mw.gate_exps || !mw.up_exps || !mw.down_exps) return false;
        if (!kolibri_prefill_moe_supported(h.d, h.expert_ff, mw.gate_exps->type, mw.up_exps->type,
                                           mw.down_exps->type)) {
            return false;
        }
    }
    return true;
}

struct KolibriSeqLayout {
    uint32_t n_window = 0;
    uint32_t n_sparse = 0;
    uint32_t n_kv_own = 0;
    uint32_t n_moe = 0;
    int ring_cap = 0;           // window + BMAX (521)
    int raw_cap = 0;            // pool_block + BMAX (24)
    int max_blk = 0;            // (max_ctx + pool_block - 1) / pool_block + 1
    size_t ring_one = 0;        // bytes of one sliding ring [ring_cap, 2, n_kv, hd] f16
    size_t raw_one = 0;         // bytes of one raw K0 staging ring [raw_cap, hd] f32
    size_t blk_sum_one = 0;     // bytes of one block-16 summary buffer [max_blk, 72]
    size_t state_bytes = 0;     // contiguous live/saved blob (all rings + raw_k0 + blk_sum)
    size_t kv_own_row = 0;      // bytes of one position of K+V in one owning sparse layer (2 * n_kv * 72)
    size_t kv_row_bytes = 0;    // sum over owning sparse layers of kv_own_row
    size_t kv_total_bytes = 0;  // max_ctx * kv_row_bytes
};

inline size_t align256(size_t v) { return (v + 255) & ~size_t{255}; }

inline KolibriSeqLayout compute_kolibri_seq_layout(const Kolibri1Hparams& h, int64_t max_ctx) {
    KolibriSeqLayout l{};
    for (uint32_t i = 0; i < h.n_layer; ++i) {
        if (h.is_window[i]) {
            ++l.n_window;
        } else {
            ++l.n_sparse;
            if (h.owns_kv(i)) ++l.n_kv_own;
        }
        if (h.is_moe(i)) ++l.n_moe;
    }
    const uint64_t ctx = static_cast<uint64_t>(std::max<int64_t>(1, max_ctx));
    const uint64_t pblk = std::max<uint64_t>(1, h.pool_block);
    l.ring_cap = static_cast<int>(h.window) + backend::BMAX;
    l.raw_cap = static_cast<int>(h.pool_block) + backend::BMAX;
    l.max_blk = static_cast<int>((ctx + pblk - 1) / pblk + 1);
    l.ring_one = align256(static_cast<size_t>(l.ring_cap) * 2 * h.n_head_kv * h.head_dim * sizeof(uint16_t));
    l.raw_one = align256(static_cast<size_t>(l.raw_cap) * h.head_dim * sizeof(float));
    l.blk_sum_one = align256(static_cast<size_t>(l.max_blk) * kNvfp4HeadBytes);
    l.state_bytes =
        static_cast<size_t>(l.n_window) * l.ring_one + static_cast<size_t>(l.n_kv_own) * (l.raw_one + l.blk_sum_one);
    l.kv_own_row = static_cast<size_t>(2) * h.n_head_kv * kNvfp4HeadBytes;
    l.kv_row_bytes = static_cast<size_t>(l.n_kv_own) * l.kv_own_row;
    l.kv_total_bytes = static_cast<size_t>(ctx) * l.kv_row_bytes;
    return l;
}

struct KolibriOffloadPlan {
    OffloadPlan base;
    uint32_t n_moe = 0;
    size_t one_exp_bytes = 0;  // gate + up + down for one expert (256-aligned)
};

inline OffloadPlan& base_of(KolibriOffloadPlan& p) { return p.base; }  // found by choose_seq_step (kv_plan.h)

inline KolibriOffloadPlan plan_kolibri_offload_vram(const WeightPlan& wp, const Kolibri1Hparams& h,
                                                    const KolibriSeqLayout& sl, const OffloadLimits& lim) {
    KolibriOffloadPlan out{};
    OffloadPlan& p = out.base;
    out.n_moe = sl.n_moe;
    out.one_exp_bytes = align256(wp.expert_bytes);
    p.n_expert = static_cast<int>(h.n_expert);

    const size_t n_seq = 1 + static_cast<size_t>(lim.count().extra());
    // Live + saved state blob per slot + owning NVFP4 KV caches
    const double kv_share = static_cast<double>(backend::counted_cells(lim.count(), lim.max_ctx)) /
                            static_cast<double>(std::max<int64_t>(1, lim.max_ctx));
    const size_t state_kv = n_seq * 2 * sl.state_bytes + static_cast<size_t>(sl.kv_total_bytes * kv_share);
    size_t usable = (lim.free_vram > lim.reserve_vram) ? (lim.free_vram - lim.reserve_vram) : 0;
    if (lim.vram_cap_bytes > 0) usable = std::min(usable, lim.vram_cap_bytes);
    p.usable_vram_bytes = usable;

    const size_t per_slot = static_cast<size_t>(sl.n_moe) * out.one_exp_bytes;
    const size_t total_exp = static_cast<size_t>(h.n_expert) * per_slot;
    const size_t res_fixed = wp.embedding + wp.dense + state_kv + kKolibriScratchBytes;
    if (lim.forced_slots < 0 && res_fixed + total_exp <= usable) {
        p.fixed_vram_bytes = res_fixed;
        p.dense_fits = true;
        p.slots_per_layer = p.n_expert;
        p.expert_vram_bytes = total_exp;
        p.resident = true;
        return out;
    }

    plan_host_tier(wp, lim, p, true);
    const size_t emb_vram = p.host_embd ? 0 : wp.embedding;
    p.fixed_vram_bytes = emb_vram + wp.dense + state_kv + kKolibriScratchBytes;
    p.dense_fits = p.fixed_vram_bytes <= usable;
    if (!p.dense_fits) return out;

    const int slots = compute_vram_slots(usable, p.fixed_vram_bytes, per_slot, p.n_expert, lim.forced_slots);
    p.slots_per_layer = slots;
    p.expert_vram_bytes = static_cast<size_t>(slots) * per_slot;
    p.resident = (slots >= p.n_expert);
    return out;
}

// Bandwidth-scaled pass cost estimate (ms) for Generator width selection (Kolibri 1.1: 75B-A3.4B, 48 MoE layers).
inline backend::PassCosts cuda_pass_costs_kolibri1(double bw_gbps = 448.0, bool resident = false) {
    backend::PassCosts c{};
    const double scale = std::clamp(448.0 / std::max(100.0, bw_gbps), 0.45, 2.0);
    const double res_p[backend::BMAX + 1] = {0.0, 8.5, 10.6, 12.4, 14.1, 15.6, 17.1, 18.6, 20.0};
    const double off_p[backend::BMAX + 1] = {0.0, 12.5, 16.5, 19.8, 22.8, 25.5, 28.0, 30.5, 33.0};
    const double* src = resident ? res_p : off_p;
    for (int i = 0; i <= backend::BMAX; ++i) {
        c.pass[i] = src[i] * scale;
        c.multi[i] = src[i] * scale;
    }
    return c;
}

// Worst-case FP16 element count for Kolibri 1.1 prefill w_sc_ dequantization scratch.
// Covers attention Q/K/V/O, dense FFN, shared expert, and MoE router projections (LM head NLL is strip-tiled).
inline size_t kolibri_prefill_max_w_elems(const Kolibri1Hparams& h) {
    constexpr const char* kCtx = "CUDA kolibri1 prefill";
    const size_t d = static_cast<size_t>(h.d);
    const size_t aq = checked_mul_size(static_cast<size_t>(h.n_head), static_cast<size_t>(h.head_dim), kCtx);
    const size_t akv = checked_mul_size(static_cast<size_t>(h.n_head_kv), static_cast<size_t>(h.head_dim), kCtx);
    const size_t max_rows = std::max({d, aq, akv, static_cast<size_t>(h.dense_ff), static_cast<size_t>(h.shexp_ff),
                                      static_cast<size_t>(h.n_expert)});
    return checked_f16_elems(checked_mul_size(max_rows, d, kCtx), kCtx);
}

constexpr int kKolibriNllRowTileCap = 4096;

struct NllTileCaps {
    int vocab = 0;
    int k = 0;
    int sub_toks = 0;
    size_t w_sc_elems = 0;
    size_t tile_out_floats = 0;
    int max_tile = kKolibriNllRowTileCap;
};

struct NllStripPlan {
    int row_tile = 0;
    int n_strips = 0;
};

struct NllStripSlice {
    int row_off = 0;
    int rows = 0;
    int64_t byte_off = 0;
};

// Derive LM-head NLL strip height from w_sc_ (halves) and tile output scratch (floats) capacities.
inline NllStripPlan plan_kolibri_nll_strips(const NllTileCaps& c) {
    if (c.vocab <= 0 || c.k <= 0 || c.sub_toks <= 0 || c.max_tile <= 0) return {};
    const size_t by_w = c.w_sc_elems / static_cast<size_t>(c.k);
    const size_t by_y = c.tile_out_floats / static_cast<size_t>(c.sub_toks);
    const size_t cap = std::min({static_cast<size_t>(c.vocab), static_cast<size_t>(c.max_tile), by_w, by_y});
    if (cap == 0) return {};
    const int rt = static_cast<int>(cap);
    return {rt, static_cast<int>((static_cast<int64_t>(c.vocab) + rt - 1) / rt)};
}

inline NllStripSlice kolibri_nll_strip(int vocab, int row_tile, int64_t row_bytes, int strip_idx) {
    if (vocab <= 0 || row_tile <= 0 || row_bytes < 0 || strip_idx < 0) return {};
    const int64_t r0 = static_cast<int64_t>(strip_idx) * row_tile;
    if (r0 >= vocab) return {};
    const int nr = static_cast<int>(std::min<int64_t>(row_tile, vocab - r0));
    return {static_cast<int>(r0), nr, r0 * row_bytes};
}

// The planes of the saved KV rows: one per KV-owning layer (see kv_plane_widths.h)
inline std::vector<size_t> kv_widths(const KolibriSeqLayout& l) {
    return std::vector<size_t>(l.n_kv_own, l.kv_own_row);
}

}  // namespace tona::cuda::kolibri
