// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for Inkling-2-Mini VRAM and MoE host-RAM expert offload planning (models/inkling/vram_plan.h).
#include <cstdio>
#include <exception>
#include <stdexcept>

#include "models/inkling/vram_plan.h"

namespace {

int fails = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        fails++;
    }
}

using tona::inkling::plan_vram;
using tona::inkling::VramBudget;
using tona::inkling::VramPlan;

// Inkling-2-Mini IQ3_S realistic geometry (11.43 GB total: ~1.5 GB dense + ~9.5 GB experts, 32 KB/pos global KV, F16)
VramBudget inkling_budget(double free_gb, double reserve_gb, int64_t wanted_ctx, bool drafter) {
    VramBudget b;
    b.free_vram = (int64_t)(free_gb * 1e9);
    b.reserve = (int64_t)(reserve_gb * 1e9);
    b.non_expert_weights = (int64_t)(1.5e9);
    b.expert_weights = (int64_t)(9.5e9);
    b.fixed_buffers = (int64_t)(0.75e9);
    b.drafter_bytes = drafter ? (int64_t)(0.55e9) : 0;
    b.bytes_per_pos = 32768;  // 8 global visits * 8 KV heads * 128 head_dim * 4 bytes (F16 K and V)
    b.wanted_ctx = wanted_ctx;
    b.n_expert = 128;
    return b;
}

void test_16gb_full_vram() {
    const VramPlan p = plan_vram(inkling_budget(15.5, 1.07, 16384, true));
    expect(!p.offload(), "16 GB + DSpark stays 100 % VRAM resident");
    expect(p.vram_experts_per_layer == 128, "16 GB keeps all 128 experts/layer in VRAM");
    expect(p.vram_experts.size() == 24, "16 GB populates all 24 layer counts");
    for (int v : p.vram_experts) expect(v == 128, "16 GB keeps every layer at 128/128");
    expect(p.host_expert_bytes == 0, "16 GB uses 0 host expert bytes");
    expect(p.max_ctx == 16384, "16 GB honors full 16384 context");
}

void test_12gb_offload_dspark() {
    const VramPlan p = plan_vram(inkling_budget(12.0, 1.07, 16384, true));
    expect(p.offload(), "12 GB + DSpark enables MoE host-RAM offload");
    expect(p.vram_experts_per_layer >= 90 && p.vram_experts_per_layer < 128,
           "12 GB keeps ~100/128 experts/layer average in VRAM");
    expect(p.vram_experts.size() == 24, "12 GB populates all 24 layer counts");
    for (int il = 6; il < 18; il++) expect(p.vram_experts[(size_t)il] == 128, "12 GB keeps looped core 100 % in VRAM");
    for (int il = 0; il < 6; il++)
        expect(p.vram_experts[(size_t)il] > 50 && p.vram_experts[(size_t)il] < 128,
               "12 GB splits remaining VRAM onto prelude");
    for (int il = 18; il < 24; il++)
        expect(p.vram_experts[(size_t)il] > 50 && p.vram_experts[(size_t)il] < 128,
               "12 GB splits remaining VRAM onto coda");
    expect(p.host_expert_bytes > 0 && p.vram_expert_bytes > 0, "12 GB splits experts across VRAM and host RAM");
    expect(p.max_ctx == 16384, "12 GB honors 16384 context (KV is only 384 MB)");
}

void test_8gb_offload_dspark() {
    const VramPlan p = plan_vram(inkling_budget(8.0, 1.07, 8192, true));
    expect(p.offload(), "8 GB + DSpark enables MoE host-RAM offload");
    expect(p.vram_experts_per_layer >= 40 && p.vram_experts_per_layer <= 65,
           "8 GB keeps ~50/128 experts/layer average in VRAM");
    for (int il = 6; il < 18; il++)
        expect(p.vram_experts[(size_t)il] >= 90 && p.vram_experts[(size_t)il] <= 128,
               "8 GB concentrates VRAM into looped core [6..17]");
    for (int il = 0; il < 6; il++) expect(p.vram_experts[(size_t)il] == 0, "8 GB offloads prelude before core");
    for (int il = 18; il < 24; il++) expect(p.vram_experts[(size_t)il] == 0, "8 GB offloads coda before core");
    expect(p.max_ctx == 8192, "8 GB honors 8192 context");

    // Huge requested context on 8 GB: the smallest offered context (65,536) first, then the experts in the core layers
    const VramPlan p_huge = plan_vram(inkling_budget(8.0, 1.07, 262144, true));
    expect(p_huge.max_ctx == tona::inkling::kSmallestOfferedCtx,
           "8 GB plans the smallest offered context for a huge request");
    expect(p_huge.vram_experts_per_layer >= 20, "8 GB keeps >= 20 expert slots/layer next to that context");
    expect(p_huge.vram_experts[6] >= 40 && p_huge.vram_experts[0] == 0, "8 GB huge ctx still prioritizes looped core");
    // A card that cannot hold the smallest offered context next to the dense weights refuses
    bool refused = false;
    try {
        (void)plan_vram(inkling_budget(5.0, 1.07, 262144, true));
    } catch (const std::runtime_error&) {
        refused = true;
    }
    expect(refused, "5 GB refuses a request whose smallest offered context does not fit");
}

void test_insufficient_vram_throws() {
    bool threw = false;
    try {
        (void)plan_vram(inkling_budget(2.5, 1.07, 4096, true));
    } catch (const std::runtime_error&) {
        threw = true;
    }
    expect(threw, "2.5 GB VRAM throws clean error when dense weights + state do not fit");
}

void test_host_ram_budget() {
    auto b_ok = inkling_budget(8.0, 1.07, 8192, true);
    b_ok.free_host_ram = 12ll * 1024 * 1024 * 1024;
    const VramPlan p = plan_vram(b_ok);
    expect(p.offload() && (int64_t)p.host_expert_bytes <= b_ok.free_host_ram, "8 GB + 12 GiB free host RAM succeeds");

    bool threw = false;
    try {
        auto b_low = inkling_budget(8.0, 1.07, 8192, true);
        b_low.free_host_ram = 1ll * 1024 * 1024 * 1024;
        (void)plan_vram(b_low);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    expect(threw, "8 GB with insufficient host RAM throws actionable error");
}

// Mixed-bpw GSQ-RCO: core layers [6..17] hold higher-bit quants (~480 MB/layer) than prelude/coda (~312 MB/layer).
// Exact per-layer accounting must never overshoot the 8 GB or 12 GB VRAM cap (old uniform slot math overshot ~0.45 GB).
void check_mixed_bpw_cap(double free_gb, int64_t wanted_ctx) {
    VramBudget b = inkling_budget(free_gb, 1.07, wanted_ctx, true);
    b.layer_expert_bytes.resize(24);
    int64_t total_exp = 0;
    for (int il = 0; il < 24; il++) {
        const int64_t per_e = (il >= 6 && il < 18) ? 3932160LL : 2555904LL;  // 3.75 MiB core vs 2.44 MiB outer
        b.layer_expert_bytes[(size_t)il] = per_e * 128;
        total_exp += b.layer_expert_bytes[(size_t)il];
    }
    b.expert_weights = total_exp;
    const VramPlan p = plan_vram(b);
    int64_t actual_vram_exp = 0;
    for (int il = 0; il < 24; il++)
        actual_vram_exp += (int64_t)p.vram_experts[(size_t)il] * (b.layer_expert_bytes[(size_t)il] / 128);
    const int64_t exp_cap = (b.free_vram - b.reserve) -
                            (b.non_expert_weights + b.fixed_buffers + b.drafter_bytes + p.max_ctx * b.bytes_per_pos);
    expect(actual_vram_exp <= exp_cap, "mixed-bpw GSQ-RCO never overshoots VRAM cap");
    expect((size_t)actual_vram_exp == p.vram_expert_bytes, "vram_expert_bytes matches exact per-layer sum");
    expect(p.vram_expert_bytes + p.host_expert_bytes == (size_t)total_exp, "vram + host expert bytes equal total");
    expect(p.vram_experts[6] >= p.vram_experts[0], "mixed-bpw GSQ-RCO prioritizes looped core over prelude/coda");
}

void test_mixed_bpw_gsq_rco_exact_cap() {
    check_mixed_bpw_cap(12.0, 16384);
    check_mixed_bpw_cap(8.0, 8192);
}

// Issue 1630: 16 GB RX 9060 XT, VRAM capped to 14.5 GB, wanted context 262144. All experts fit with only ~3930
// positions of KV (35.6 KB/pos); the planner must offload some experts to host RAM to reach a usable context.
VramBudget budget_1630(int64_t wanted_ctx, int64_t free_host_ram) {
    VramBudget b;
    b.free_vram = 14500000000LL;
    b.reserve = 1000000000LL;
    b.non_expert_weights = 1500000000LL;
    b.fixed_buffers = 750000000LL;
    b.drafter_bytes = 550000000LL;
    b.bytes_per_pos = 35624;
    b.wanted_ctx = wanted_ctx;
    b.n_expert = 128;
    b.free_host_ram = free_host_ram;
    // Leaves exactly 3930 positions of KV when every expert is resident.
    b.expert_weights =
        (b.free_vram - b.reserve) - (b.non_expert_weights + b.fixed_buffers + b.drafter_bytes) - 3930 * b.bytes_per_pos;
    return b;
}

void test_16gb_context_beats_full_vram_fit() {
    const VramPlan p = plan_vram(budget_1630(262144, 40ll << 30));
    expect(p.max_ctx > 3930 * 8, "16 GB with a 262144 wish plans far more than the all-in-VRAM 3930 positions");
    expect(p.offload() && p.host_expert_bytes > 0, "16 GB moves some experts to host RAM to make room for KV");
    expect(p.vram_experts_per_layer >= 80, "16 GB keeps most expert slots in VRAM");
    for (int il = 6; il < 18; il++) expect(p.vram_experts[(size_t)il] == 128, "16 GB keeps the looped core resident");
    const VramBudget b = budget_1630(262144, 40ll << 30);
    const int64_t used = (int64_t)p.vram_expert_bytes + p.max_ctx * b.bytes_per_pos;
    expect(used <= (b.free_vram - b.reserve) - (b.non_expert_weights + b.fixed_buffers + b.drafter_bytes),
           "16 GB offload plan stays inside the VRAM budget");
}

void test_fast_path_boundaries() {
    // wanted fits with every expert resident: unchanged fast path
    const VramPlan fit = plan_vram(budget_1630(3930, 40ll << 30));
    expect(!fit.offload() && fit.max_ctx == 3930, "wanted context that fits keeps all experts in VRAM");
    // tiny wanted context (tests, mini models)
    const VramPlan tiny = plan_vram(budget_1630(512, 40ll << 30));
    expect(!tiny.offload() && tiny.max_ctx == 512, "tiny wanted context keeps all experts in VRAM");
    // no host RAM for the offload: keep the all-in-VRAM layout and its smaller context
    const VramPlan no_ram = plan_vram(budget_1630(262144, 1ll << 20));
    expect(!no_ram.offload() && no_ram.max_ctx == 3930, "no host RAM for offload falls back to all-in-VRAM context");
    // never smaller than the all-in-VRAM fit: wanted just above it gets at least that
    const VramPlan above = plan_vram(budget_1630(4000, 40ll << 30));
    expect(above.max_ctx >= 3930, "wanted just above the all-in-VRAM fit never plans less than that fit");
    expect(above.max_ctx == 4000, "wanted just above the all-in-VRAM fit is reached");
}

}  // namespace

int main() {
    try {
        test_16gb_full_vram();
        test_12gb_offload_dspark();
        test_8gb_offload_dspark();
        test_insufficient_vram_throws();
        test_host_ram_budget();
        test_mixed_bpw_gsq_rco_exact_cap();
        test_16gb_context_beats_full_vram_fit();
        test_fast_path_boundaries();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_inkling_vram_plan: unexpected exception: %s\n", e.what());
        return 1;
    }
    if (fails) {
        std::fprintf(stderr, "test_inkling_vram_plan: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("test_inkling_vram_plan: all ok\n");
    return 0;
}
