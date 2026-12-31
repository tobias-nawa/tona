// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host-side tests of the CUDA KV split plan: when it applies, how much stays in VRAM, what the RAM allows.
#include <cstdint>
#include <vector>

#include "backends/cuda/kv_plan.h"
#include "backends/cuda/models/nemotron_h/nh_plan.h"
#include "backends/cuda/tests/unit/plan_lone_chat.h"
#include "backends/cuda/vram_audit.h"
#include "testing/test_support.h"

namespace {

using tona::Qwen35Hparams;
using tona::WeightPlan;
using namespace tona::cuda;

constexpr size_t kGiB = 1ull << 30;

Qwen35Hparams ornith_hp() {
    Qwen35Hparams h;
    h.n_layer = 40;
    h.d = 2048;
    h.full_attn_interval = 4;
    h.dn_k_heads = 16;
    h.dn_v_heads = 32;
    h.dn_head_dim = 128;
    h.dn_conv = 4;
    h.n_head = 16;
    h.n_head_kv = 2;
    h.head_dim = 256;
    h.rope_dims = 64;
    h.n_expert = 256;
    h.n_expert_used = 8;
    h.expert_ff = 512;
    h.shexp_ff = 512;
    h.vocab = 248320;
    return h;
}

WeightPlan ornith_wp() {
    WeightPlan wp;
    wp.embedding = 300ull * 1024 * 1024;
    wp.dense = 1400ull * 1024 * 1024;
    wp.expert_bytes = 2039808ull;
    wp.experts = wp.expert_bytes * 40 * 256;
    return wp;
}

OffloadLimits card(size_t vram_gib, int64_t ctx) {
    OffloadLimits lim;
    lim.max_ctx = ctx;
    lim.free_vram = (vram_gib * kGiB) - 200ull * 1024 * 1024;
    lim.total_ram_bytes = 64 * kGiB;
    lim.free_ram_bytes = 56 * kGiB;
    return lim;
}

void test_fitting_context_is_untouched() {
    const Qwen35Hparams hp = ornith_hp();
    const SeqLayout sl = compute_seq_layout(hp);
    const WeightPlan wp = ornith_wp();
    for (const int64_t ctx : {int64_t{4096}, int64_t{32768}, int64_t{100000}}) {
        const OffloadLimits lim = card(16, ctx);
        const OffloadPlan a = plan_offload_vram(wp, hp, sl, lim), b = plan_offload_vram_split(wp, hp, sl, lim);
        EXPECT(a.dense_fits && b.dense_fits);
        EXPECT(b.slots_per_layer == a.slots_per_layer && b.fixed_vram_bytes == a.fixed_vram_bytes);
        EXPECT(b.kv_pinned_bytes == 0 && b.kv_hot >= ctx && b.max_ctx == ctx);
    }
}

void test_context_that_did_not_fit_gets_a_head() {
    const Qwen35Hparams hp = ornith_hp();
    const SeqLayout sl = compute_seq_layout(hp);
    const WeightPlan wp = ornith_wp();
    constexpr int64_t kCtx = 262144;
    // 6 GB card: 5.4 GB of F16 KV at 262,144 cells next to 1.7 GB of dense weights cannot fit, the head can
    OffloadLimits lim = card(6, kCtx);
    EXPECT(!plan_offload_vram(wp, hp, sl, lim).dense_fits);
    const OffloadPlan p = plan_offload_vram_split(wp, hp, sl, lim);
    EXPECT(p.dense_fits && p.max_ctx == kCtx);
    EXPECT(p.kv_hot > 0 && p.kv_hot < kCtx && p.kv_hot % 256 == 0);
    EXPECT(p.kv_pinned_bytes == sl.n_attn * static_cast<size_t>(kCtx - p.kv_hot) * 2 * sl.kv_half_one);
    EXPECT(p.fixed_vram_bytes <= p.usable_vram_bytes);

    // off: the old failure, unchanged
    KvPlanOptions off;
    off.mode = KvSplitMode::kOff;
    EXPECT(!plan_offload_vram_split(wp, hp, sl, lim, off).dense_fits);

    // the pinned bytes leave less RAM for the experts
    OffloadLimits tight = lim;
    tight.free_ram_bytes = 12 * kGiB;
    const OffloadPlan q = plan_offload_vram_split(wp, hp, sl, tight);
    EXPECT(q.dense_fits && q.pin_expert_bytes < wp.experts);
    EXPECT(q.pin_expert_bytes + q.kv_pinned_bytes <= tight.free_ram_bytes);
}

void test_ram_cuts_the_context_not_the_run() {
    const Qwen35Hparams hp = ornith_hp();
    const SeqLayout sl = compute_seq_layout(hp);
    const WeightPlan wp = ornith_wp();
    OffloadLimits lim = card(6, 262144);
    lim.free_ram_bytes = 8 * kGiB;  // 8 GiB less the 4.5 GB headroom: about 3.5 GB for the cold cells
    lim.total_ram_bytes = 16 * kGiB;
    const OffloadPlan p = plan_offload_vram_split(wp, hp, sl, lim);
    EXPECT(p.dense_fits && p.max_ctx < 262144 && p.max_ctx > p.kv_hot && p.max_ctx % 256 == 0);
    EXPECT(p.kv_pinned_bytes <= 8 * kGiB - 4500ull * 1000 * 1000);
    lim.free_ram_bytes = 4 * kGiB;  // below the headroom: no cold cells, the head is the context
    const OffloadPlan r = plan_offload_vram_split(wp, hp, sl, lim);
    EXPECT(r.dense_fits && r.kv_pinned_bytes == 0 && r.max_ctx == r.kv_hot);
}

void test_always_and_override() {
    const Qwen35Hparams hp = ornith_hp();
    const SeqLayout sl = compute_seq_layout(hp);
    const WeightPlan wp = ornith_wp();
    const OffloadLimits lim = card(16, 262144);
    KvPlanOptions always;
    always.mode = KvSplitMode::kAlways;
    const OffloadPlan a = plan_offload_vram_split(wp, hp, sl, lim, always);
    EXPECT(a.dense_fits && a.kv_hot < 262144 && a.kv_pinned_bytes > 0);  // 13.5 % of the free VRAM: 65,536 cells in F16
    KvPlanOptions gb;
    gb.vram_gb = 1.0;
    const OffloadPlan b = plan_offload_vram_split(wp, hp, sl, lim, gb);
    EXPECT(b.dense_fits && b.kv_hot < a.kv_hot && b.kv_pinned_bytes > a.kv_pinned_bytes);
}

void test_two_sequences_share_the_budget() {
    const Qwen35Hparams hp = ornith_hp();
    const SeqLayout sl = compute_seq_layout(hp);
    const WeightPlan wp = ornith_wp();
    OffloadLimits lim = card(6, 262144);
    const OffloadPlan one = plan_offload_vram_split(wp, hp, sl, lim);
    lim.seqs = 2;
    const OffloadPlan two = plan_offload_vram_split(wp, hp, sl, lim);
    // The second conversation counts its state and first step, not a second full cache (core/memory/seq_kv_terms.h):
    // the first keeps its hot head and its pinned cells whole, and the slots lose only the extra state
    EXPECT(one.dense_fits && two.dense_fits && two.kv_hot == one.kv_hot);
    EXPECT(two.kv_pinned_bytes == one.kv_pinned_bytes);
    EXPECT(two.max_ctx == one.max_ctx && two.slots_per_layer <= one.slots_per_layer);
}

// The first conversation never gets less context or KV head than alone, and loses expert slots only to the second
// one's state and first step, on every card from 8 to 24 GB
void test_second_conversation_costs_the_first_nothing_but_its_state() {
    const Qwen35Hparams hp = ornith_hp();
    const SeqLayout sl = compute_seq_layout(hp);
    const WeightPlan wp = ornith_wp();
    const size_t slot_bytes = wp.expert_bytes * 40;  // one slot index in the 40 layers of one matrix set
    const size_t extra = 3 * sl.recurrent + static_cast<size_t>(tona::backend::kv_step_init(262144)) * sl.kv_row() +
                         estimate_mtp_vram(wp, hp, sl, {2}, 262144) - estimate_mtp_vram(wp, hp, sl, {1}, 262144);
    for (const size_t gib : {8, 12, 16, 24}) {
        OffloadLimits lim = card(gib, 262144);
        const OffloadPlan one = plan_offload_vram_split(wp, hp, sl, lim);
        lim.seqs = 2;
        const OffloadPlan two = plan_offload_vram_split(wp, hp, sl, lim);
        EXPECT(one.dense_fits && two.dense_fits);
        EXPECT(two.max_ctx == one.max_ctx && two.kv_hot == one.kv_hot);
        EXPECT(two.slots_per_layer <= one.slots_per_layer);
        EXPECT(static_cast<size_t>(one.slots_per_layer - two.slots_per_layer) <= extra / slot_bytes + 1);
        lim.seqs = 1;
        test_lone::expect_lone_chat_keeps(
            lim, [&](const OffloadLimits& l) { return plan_offload_vram_split(wp, hp, sl, l); });
    }
}

// Bolt: 8 attention layers of 2 KV heads of 128, one buffer of 8,192 bytes per cell and sequence
void test_bolt_split() {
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
    up_t.bytes = down_t.bytes = 256ull * 1024 * 1024;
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
    tona::WeightPlan wp;
    wp.embedding = 570ull * 1024 * 1024;
    wp.dense = 7200ull * 1024 * 1024;
    wp.dense_lm_head = 570ull * 1024 * 1024;
    wp.experts = 14000ull * 1024 * 1024;
    const KvShape shape{1, 0, sl.kv_row_bytes, sl.kv_row_bytes};
    auto plan = [&](const OffloadLimits& l) { return plan_nh_offload_vram(wp, h, layers, sl, l); };

    OffloadLimits lim = card(10, 262144);  // 2.1 GB of KV next to 7.2 GB of dense weights: does not fit 10 GB
    EXPECT(!plan(lim).base.dense_fits);
    const NhOffloadPlan p = plan_kv_split<NhOffloadPlan>(shape, lim, {}, plan);
    EXPECT(p.base.dense_fits && p.base.kv_hot > 0 && p.base.kv_hot < 262144 && p.base.max_ctx == 262144);
    EXPECT(p.base.kv_pinned_bytes == sl.kv_row_bytes * static_cast<size_t>(262144 - p.base.kv_hot));
    // The prefill scratch for the cold cells is in the loan's pool or off, never half
    EXPECT(!(p.base.stage_cells > 0 && p.base.stage_wanted_bytes > 0));
    EXPECT(p.base.stage_cells == 0 ||
           (p.base.borrow_prefill_scratch && p.base.prefill_pool_bytes >= static_cast<size_t>(p.base.stage_cells) *
                                                                              sl.kv_row_bytes / sl.kv_k_cell.size()));

    lim = card(24, 16384);  // fits whole: the plan is the old one
    const NhOffloadPlan whole = plan(lim), same = plan_kv_split<NhOffloadPlan>(shape, lim, {}, plan);
    EXPECT(same.base.kv_pinned_bytes == 0 && same.base.slots_per_layer == whole.base.slots_per_layer &&
           same.base.fixed_vram_bytes == whole.base.fixed_vram_bytes);
}

// int8 rows (models/kv_int8.h): the HIP row, 1,152 bytes per Ornith layer, so the same budget holds 1.78 times the
// cells; the MTP cache has the trunk's row format and stays whole
void test_int8_rows() {
    const Qwen35Hparams hp = ornith_hp();
    const SeqLayout f16 = compute_seq_layout(hp), i8 = compute_seq_layout(hp, true);
    EXPECT(i8.kv_row8 == 1152 && i8.kv_row8 == tona::kv8::row_bytes(2, 256));
    EXPECT(f16.kv_row() == size_t{10} * 2048 &&
           i8.kv_row() == size_t{10} * 1152);  // 20,480 against 11,520 bytes per cell
    EXPECT(i8.kv_k_one() == 1152 && i8.kv_v_one() == 0 && f16.kv_v_one() == 1024);
    EXPECT(i8.kv_half_one == f16.kv_half_one);  // the F16 width stays; the MTP cache takes the trunk's row
    EXPECT(i8.kv_k_one() + i8.kv_v_one() == 1152 &&
           f16.kv_k_one() + f16.kv_v_one() == 2048);  // 224 MiB less at 262,144
    const WeightPlan wp = ornith_wp();
    const OffloadLimits lim = card(8, 262144);  // below the 128,000-cell policy cap in both formats
    KvPlanOptions always;
    always.mode = KvSplitMode::kAlways;
    always.int8 = false;
    const OffloadPlan a16 = plan_offload_vram_split(wp, hp, f16, lim, always);
    always.int8 = true;
    const OffloadPlan a8 = plan_offload_vram_split(wp, hp, i8, lim, always);
    EXPECT(a16.dense_fits && a8.dense_fits && a8.kv_hot > a16.kv_hot * 3 / 2 && a8.kv_hot < a16.kv_hot * 2);
    EXPECT(a8.kv_pinned_bytes == i8.kv_row() * static_cast<size_t>(262144 - a8.kv_hot));
    EXPECT(a8.kv_pinned_bytes < a16.kv_pinned_bytes);  // less PCIe traffic and less pinned RAM for the same context
}

// Bolt: the int8 row of a layer with 2 KV heads of 128 is 576 bytes, 1.78 times less than F16 (1,024)
void test_bolt_int8_row() {
    tona::NemotronHparams h;
    h.head_dim = 128;
    tona::NemotronLayer ly;
    ly.kind = tona::BoltBlockKind::Attention;
    ly.n_kv = 2;
    const NhSeqLayout l16 = compute_nh_seq_layout(h, {ly}), l8 = compute_nh_seq_layout(h, {ly}, true);
    EXPECT(l16.kv_row_bytes == 1024 && l8.kv_row_bytes == 576 && l8.kv_row8[0] == 576 && l8.kv_v_cell[0] == 0);
    EXPECT(l8.kv_row_bytes == static_cast<size_t>(tona::kv8::row_bytes(2, 128)));
}

// The load line: planned (fixed + experts) against allocated, and the free memory once a growing cache is whole
void test_vram_audit_line() {
    constexpr size_t M = 1048576;
    OffloadPlan op;
    op.fixed_vram_bytes = 9000 * M, op.expert_vram_bytes = 3000 * M;
    VramAudit a;
    a.family = "t", a.free_before = 15848 * M, a.free_after = 3196 * M, a.weights = 11000 * M, a.run = 1300 * M;
    a.cache_whole = 2880 * M, a.cache_now = 180 * M;
    const std::string t = vram_audit_text(op, 768 * M, a);
    EXPECT(t.contains("planned 12000 MiB"));
    EXPECT(t.contains("allocated 12300 MiB"));
    EXPECT(t.contains("difference +3000 MiB"));  // 300 over the plan, plus 2700 still to grow
    EXPECT(t.contains("496 once the cache is whole"));
    a.in_reserve = 900 * M;
    EXPECT(vram_audit_text(op, 768 * M, a).contains("planned 12900 MiB"));
    // a step that allocated 1000 MiB while the card lost 1136: 136 MiB outside our buffers
    const std::string st = vram_step_text("t", "weights", 15000 * M, 13864 * M, 1000 * M, 120 * M);
    EXPECT(st.contains(
        "free fell by 1136 MiB (+136 outside, of which 2 MiB rounding of the large buffers 120), 13864 MiB free"));
}

}  // namespace

int main() {
    return tona::test::run("cuda_kv_plan", [] {
        test_fitting_context_is_untouched();
        test_context_that_did_not_fit_gets_a_head();
        test_ram_cuts_the_context_not_the_run();
        test_always_and_override();
        test_two_sequences_share_the_budget();
        test_second_conversation_costs_the_first_nothing_but_its_state();
        test_bolt_split();
        test_int8_rows();
        test_vram_audit_line();
        test_bolt_int8_row();
    });
}
