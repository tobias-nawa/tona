// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#pragma once

#include "backends/cuda/tests/unit/plan_lone_chat.h"
// Nemotron-H (Bolt 74B) planner tests and resident/borrow mutual-exclusion invariants across all CUDA MoE planners.
#include <cstdint>
#include <vector>

#include "backends/cuda/kv_plan.h"
#include "backends/cuda/models/nemotron_h/nh_plan.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/tests/unit/test_cuda_nh_draft_plan.h"
#include "testing/test_support.h"

namespace tona::cuda::test_plan_nh {

inline void test_nh_resident_never_borrows(const tona::WeightPlan& wp, const tona::NemotronHparams& h,
                                           const std::vector<tona::NemotronLayer>& layers, const NhSeqLayout& sl) {
    // Regression: Bolt 74B + LiLiCorr reserve on 24 GB VRAM (tight boundary around try_plan_resident).
    // Resident plans must never borrow tail expert VRAM for prefill scratch (offload_ is absent when resident).
    OffloadLimits lim;
    lim.max_ctx = 16384;
    lim.seqs = 1;
    lim.free_ram_bytes = 64ull * 1024 * 1024 * 1024;
    lim.reserve_vram = 1600ull * 1024 * 1024;
    for (bool can_map : {true, false}) {
        lim.can_map_host = can_map;
        for (size_t mb = 22000; mb <= 26500; mb += 100) {
            lim.free_vram = mb * 1024ull * 1024ull;
            const NhOffloadPlan op = plan_nh_offload_vram(wp, h, layers, sl, lim);
            EXPECT(!(op.base.resident && op.base.borrow_prefill_scratch));
        }
    }
}

inline void test_nh_8gb_borrow(const tona::WeightPlan& wp, const tona::NemotronHparams& h,
                               const std::vector<tona::NemotronLayer>& layers, const NhSeqLayout& sl) {
    tona::WeightPlan wp8 = wp;
    wp8.dense = 5500ull * 1024 * 1024;
    OffloadLimits lim;
    lim.max_ctx = 16384;
    lim.seqs = 1;
    lim.free_vram = 8000ull * 1024 * 1024;
    lim.free_ram_bytes = 64ull * 1024 * 1024 * 1024;
    const NhOffloadPlan op = plan_nh_offload_vram(wp8, h, layers, sl, lim);
    EXPECT(op.base.dense_fits && !op.base.resident);
    EXPECT(op.base.prefill_chunk == 2048 && op.base.borrow_prefill_scratch && op.base.prefill_scratch_bytes == 0);
    EXPECT(op.base.borrow_layers >= 1 && op.base.borrow_layers <= 40);
}

// A cache of 6.4 GB (262,144 cells of the Coder) does not fit a 7.5 GB card next to the weights: the KV splits
inline void test_q4_kv_split(const tona::Hparams& hp, const tona::WeightPlan& wp, const Q4SeqLayout& sl,
                             size_t mtp_wb) {
    OffloadLimits lim;
    lim.max_ctx = 262144;
    lim.seqs = 1;
    lim.free_vram = 7500ull * 1024 * 1024;
    lim.free_ram_bytes = 96ull * 1024 * 1024 * 1024;
    const auto plan_fn = [&](const OffloadLimits& l) { return plan_q4_offload_vram(wp, hp, sl, l, mtp_wb); };
    const KvShape shape{1, 0, sl.kv_row(), sl.kv_row()};
    EXPECT(!plan_fn(lim).dense_fits);
    const OffloadPlan sp = plan_kv_split<OffloadPlan>(shape, lim, {}, plan_fn);
    EXPECT(sp.dense_fits && sp.max_ctx == 262144 && sp.kv_hot > 0 && sp.kv_hot < 262144);
    EXPECT(sp.kv_pinned_bytes == sl.kv_row() * static_cast<size_t>(262144 - sp.kv_hot));
    lim.max_ctx = 16384;  // a context that fits is planned as before
    const OffloadPlan fit = plan_kv_split<OffloadPlan>(shape, lim, {}, plan_fn);
    EXPECT(fit.kv_pinned_bytes == 0 && fit.slots_per_layer == plan_fn(lim).slots_per_layer);
    for (const size_t gib : {8, 12, 16, 24}) {  // the first chat keeps its start, MTP head and slots
        OffloadLimits card = lim;
        card.max_ctx = 262144;
        card.free_vram = gib * 1024ull * 1024 * 1024 - 200ull * 1024 * 1024;
        const auto split = [&](const OffloadLimits& l) { return plan_kv_split<OffloadPlan>(shape, l, {}, plan_fn); };
        test_lone::expect_lone_chat_keeps(card, split);
    }
}

inline void test_nh_lone_chat(const tona::WeightPlan& wp, const tona::NemotronHparams& h,
                              const std::vector<tona::NemotronLayer>& layers, const NhSeqLayout& sl,
                              const OffloadLimits& lim) {
    for (const size_t gib : {8, 12, 16, 24}) {  // the first chat keeps its start and slots when a second one may come
        OffloadLimits card = lim;
        card.max_ctx = 262144;
        card.free_vram = gib * 1024ull * 1024 * 1024 - 200ull * 1024 * 1024;
        const KvShape shape{1, 0, sl.kv_row_bytes, sl.kv_row_bytes, 0, 16};
        test_lone::expect_lone_chat_keeps(card, [&](const OffloadLimits& l) {
            return plan_kv_split<NhOffloadPlan>(
                shape, l, {}, [&](const OffloadLimits& x) { return plan_nh_offload_vram(wp, h, layers, sl, x); });
        });
    }
}

inline void test_nh_plan() {
    tona::NemotronHparams h;
    h.n_layer = 88;
    h.d = 4096;
    h.vocab = 131072;
    h.n_head = 32;
    h.head_dim = 128;
    h.ssm_inner = 8192;
    h.ssm_heads = 128;
    h.ssm_state = 128;
    h.ssm_groups = 8;
    h.ssm_conv = 4;
    h.latent = 1024;
    h.shexp_ff = 5376;
    h.n_expert_max = 496;
    h.expert_scale = 5.0f;

    tona::TensorInfo up_t{}, down_t{};
    up_t.bytes = 256ull * 1024 * 1024;
    down_t.bytes = 256ull * 1024 * 1024;
    std::vector<tona::NemotronLayer> layers(88);
    for (uint32_t l = 0; l < 88; ++l) {
        if (l < 40) {
            layers[l].kind = tona::BoltBlockKind::Mamba2;
        } else if (l < 48) {
            layers[l].kind = tona::BoltBlockKind::Attention;
            layers[l].n_kv = 2;
        } else {
            layers[l].kind = tona::BoltBlockKind::Moe;
            layers[l].n_expert = (l % 2 == 0) ? 256 : 496;
            layers[l].n_used = 16;
            layers[l].expert_ff = 2048;
            layers[l].moe.up_exps = &up_t;
            layers[l].moe.down_exps = &down_t;
        }
    }
    const NhSeqLayout sl = compute_nh_seq_layout(h, layers);
    EXPECT(sl.n_mamba == 40 && sl.n_attn == 8 && sl.n_moe == 40);
    EXPECT(sl.kv_row_bytes == 8ull * 2 * 2 * 128 * 2);

    tona::WeightPlan wp;
    wp.embedding = 570ull * 1024 * 1024;
    wp.dense = 7200ull * 1024 * 1024;
    wp.dense_lm_head = 570ull * 1024 * 1024;
    wp.experts = 14000ull * 1024 * 1024;

    OffloadLimits lim;
    lim.max_ctx = 16384;
    lim.seqs = 1;
    lim.free_vram = 15850ull * 1024 * 1024;
    lim.free_ram_bytes = 64ull * 1024 * 1024 * 1024;
    const NhOffloadPlan op16 = plan_nh_offload_vram(wp, h, layers, sl, lim);
    EXPECT(op16.base.dense_fits && !op16.base.resident);
    EXPECT(op16.base.borrow_prefill_scratch && op16.base.borrow_layers >= 1);
    EXPECT(op16.moe.size() == 40 && op16.base.slots_per_layer > 32);
    test_nh_8gb_borrow(wp, h, layers, sl);

    lim.free_vram = 24000ull * 1024 * 1024;
    const NhOffloadPlan op24 = plan_nh_offload_vram(wp, h, layers, sl, lim);
    EXPECT(op24.base.dense_fits && op24.base.resident && !op24.base.borrow_prefill_scratch);
    test_nh_resident_never_borrows(wp, h, layers, sl);
    test_nh_lone_chat(wp, h, layers, sl, lim);

    const tona::backend::PassCosts pc = cuda_pass_costs_nemotron_h();
    for (int i = 1; i < tona::backend::BMAX; ++i) EXPECT(pc.pass[i + 1] > pc.pass[i]);

    const tona::backend::PassCosts pp = cuda_pass_costs_nemotron_h(427.0, false, true);
    EXPECT(!pp.dflash_gate);
    EXPECT(pp.dflash_pass[4] < 2.0 * pp.dflash_pass[1]);
    for (int i = 1; i < tona::backend::BMAX; ++i) EXPECT(pp.dflash_pass[i + 1] > pp.dflash_pass[i]);
    EXPECT(cuda_pass_costs_nemotron_h(427.0, false, false).dflash_gate);
    test_nh_draft_plan::run_all();
}

inline void test_resident_never_borrows(const tona::Qwen35Hparams& ohp, const tona::Hparams& q4hp) {
    const SeqLayout osl = compute_seq_layout(ohp);
    tona::WeightPlan owp;
    owp.embedding = 300ull * 1024 * 1024;
    owp.dense = 1400ull * 1024 * 1024;
    owp.expert_bytes = 2039808ull;
    owp.experts = owp.expert_bytes * ohp.n_layer * ohp.n_expert;

    OffloadLimits lim;
    lim.max_ctx = 16384;
    lim.seqs = 1;
    lim.free_ram_bytes = 64ull * 1024 * 1024 * 1024;
    for (bool can_map : {true, false}) {
        lim.can_map_host = can_map;
        for (size_t mb = 20500; mb <= 24000; mb += 100) {
            lim.free_vram = mb * 1024ull * 1024ull;
            const OffloadPlan op = plan_offload_vram(owp, ohp, osl, lim);
            EXPECT(!(op.resident && op.borrow_prefill_scratch));
        }
    }

    const Q4SeqLayout qsl = compute_q4_seq_layout(q4hp);
    tona::WeightPlan qwp;
    qwp.embedding = 540ull * 1024 * 1024;
    qwp.dense = 2500ull * 1024 * 1024;
    qwp.dense_lm_head = 540ull * 1024 * 1024;
    qwp.expert_bytes = 1769472ull;
    qwp.experts = qwp.expert_bytes * q4hp.n_layer * q4hp.n_expert;
    for (bool can_map : {true, false}) {
        lim.can_map_host = can_map;
        for (size_t mb = 20500; mb <= 25000; mb += 100) {
            lim.free_vram = mb * 1024ull * 1024ull;
            const OffloadPlan op = plan_q4_offload_vram(qwp, q4hp, qsl, lim, 0);
            EXPECT(!(op.resident && op.borrow_prefill_scratch));
        }
    }
}

}  // namespace tona::cuda::test_plan_nh
