// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host-side tests of the CUDA KV split plan: when it applies, how much stays in VRAM, what the RAM allows.
#include <cstdint>

#include "backends/cuda/kv_plan.h"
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
    EXPECT(q.dense_fits && !q.pin_experts);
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
    EXPECT(one.dense_fits && two.dense_fits && two.kv_hot < one.kv_hot);
    EXPECT(two.kv_pinned_bytes > one.kv_pinned_bytes);  // both sequences keep the full context
}

}  // namespace

int main() {
    test_fitting_context_is_untouched();
    test_context_that_did_not_fit_gets_a_head();
    test_ram_cuts_the_context_not_the_run();
    test_always_and_override();
    test_two_sequences_share_the_budget();
    return tona::test::finish("cuda_kv_plan");
}
