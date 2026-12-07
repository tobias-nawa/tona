// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host-side VRAM/RAM planning and state layout for Kolibri 1.1 (kolibri1) on CUDA.
// Has no CUDA runtime headers so it compiles and is unit-tested under ctest -L unit even with -DTONA_BACKEND_CUDA=OFF.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "backends/cuda/models/kolibri1/nvfp4_dev.h"
#include "backends/cuda/plan.h"
#include "models/kolibri1/kolibri1.h"

namespace tona::cuda::kolibri {

constexpr size_t kKolibriScratchBytes = 384ull * 1024 * 1024;  // decode + batched prefill scratch + offload staging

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
    const int64_t ctx = std::max<int64_t>(1, max_ctx);
    l.ring_cap = static_cast<int>(h.window) + backend::BMAX;
    l.raw_cap = static_cast<int>(h.pool_block) + backend::BMAX;
    l.max_blk = static_cast<int>((ctx + h.pool_block - 1) / h.pool_block) + 1;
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

inline KolibriOffloadPlan plan_kolibri_offload_vram(const WeightPlan& wp, const Kolibri1Hparams& h,
                                                    const KolibriSeqLayout& sl, const OffloadLimits& lim) {
    KolibriOffloadPlan out{};
    OffloadPlan& p = out.base;
    out.n_moe = sl.n_moe;
    out.one_exp_bytes = align256(wp.expert_bytes);
    p.n_expert = static_cast<int>(h.n_expert);

    const size_t n_seq = static_cast<size_t>(std::max(1, lim.seqs));
    // Live + saved state blob per slot + owning NVFP4 KV caches
    const size_t state_kv = n_seq * (2 * sl.state_bytes + sl.kv_total_bytes);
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

    plan_host_tier(wp, lim, p);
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

}  // namespace tona::cuda::kolibri
