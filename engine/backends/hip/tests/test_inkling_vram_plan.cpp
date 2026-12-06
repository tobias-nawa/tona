// Unit tests for Inkling-2-Mini VRAM and MoE host-RAM expert offload planning (runtime/inkling/vram_plan.h).
#include <cstdio>
#include <exception>
#include <stdexcept>

#include "backends/hip/runtime/inkling/vram_plan.h"

namespace {

int fails = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        fails++;
    }
}

using tona::gpu::inkling::VramBudget;
using tona::gpu::inkling::VramPlan;

// Inkling-2-Mini IQ3_S realistic geometry (11.43 GB total: ~1.5 GB dense + ~9.5 GB experts, 24 KB/pos global KV)
VramBudget inkling_budget(double free_gb, double reserve_gb, int64_t wanted_ctx, bool drafter) {
    VramBudget b;
    b.free_vram = (int64_t)(free_gb * 1e9);
    b.reserve = (int64_t)(reserve_gb * 1e9);
    b.non_expert_weights = (int64_t)(1.5e9);
    b.expert_weights = (int64_t)(9.5e9);
    b.fixed_buffers = (int64_t)(0.75e9);
    b.drafter_bytes = drafter ? (int64_t)(0.55e9) : 0;
    b.bytes_per_pos = 24576;  // 6 global visits * 8 KV heads * 128 head_dim * 4 bytes
    b.wanted_ctx = wanted_ctx;
    b.n_expert = 128;
    return b;
}

void test_16gb_full_vram() {
    const VramPlan p = tona::gpu::inkling::plan_vram(inkling_budget(15.5, 1.07, 16384, true));
    expect(!p.offload(), "16 GB + DSpark stays 100 % VRAM resident");
    expect(p.vram_experts_per_layer == 128, "16 GB keeps all 128 experts/layer in VRAM");
    expect(p.vram_experts.size() == 24, "16 GB populates all 24 layer counts");
    for (int v : p.vram_experts) expect(v == 128, "16 GB keeps every layer at 128/128");
    expect(p.host_expert_bytes == 0, "16 GB uses 0 host expert bytes");
    expect(p.max_ctx == 16384, "16 GB honors full 16384 context");
}

void test_12gb_offload_dspark() {
    const VramPlan p = tona::gpu::inkling::plan_vram(inkling_budget(12.0, 1.07, 16384, true));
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
    const VramPlan p = tona::gpu::inkling::plan_vram(inkling_budget(8.0, 1.07, 8192, true));
    expect(p.offload(), "8 GB + DSpark enables MoE host-RAM offload");
    expect(p.vram_experts_per_layer >= 40 && p.vram_experts_per_layer <= 65,
           "8 GB keeps ~50/128 experts/layer average in VRAM");
    for (int il = 6; il < 18; il++)
        expect(p.vram_experts[(size_t)il] >= 90 && p.vram_experts[(size_t)il] <= 128,
               "8 GB concentrates VRAM into looped core [6..17]");
    for (int il = 0; il < 6; il++) expect(p.vram_experts[(size_t)il] == 0, "8 GB offloads prelude before core");
    for (int il = 18; il < 24; il++) expect(p.vram_experts[(size_t)il] == 0, "8 GB offloads coda before core");
    expect(p.max_ctx == 8192, "8 GB honors 8192 context");

    // Huge requested context on 8 GB is capped to <= 25 % of post-base VRAM so experts keep >= 75 %
    const VramPlan p_huge = tona::gpu::inkling::plan_vram(inkling_budget(8.0, 1.07, 262144, true));
    expect(p_huge.max_ctx < 262144 && p_huge.max_ctx >= 4096, "8 GB caps huge context to protect expert VRAM");
    expect(p_huge.vram_experts_per_layer >= 35, "8 GB retains >= 35 expert slots/layer even with huge ctx request");
    expect(p_huge.vram_experts[6] >= 70 && p_huge.vram_experts[0] == 0, "8 GB huge ctx still prioritizes looped core");
}

void test_insufficient_vram_throws() {
    bool threw = false;
    try {
        (void)tona::gpu::inkling::plan_vram(inkling_budget(2.5, 1.07, 4096, true));
    } catch (const std::runtime_error&) {
        threw = true;
    }
    expect(threw, "2.5 GB VRAM throws clean error when dense weights + state do not fit");
}

void test_host_ram_budget() {
    auto b_ok = inkling_budget(8.0, 1.07, 8192, true);
    b_ok.free_host_ram = 12ll * 1024 * 1024 * 1024;
    const VramPlan p = tona::gpu::inkling::plan_vram(b_ok);
    expect(p.offload() && (int64_t)p.host_expert_bytes <= b_ok.free_host_ram, "8 GB + 12 GiB free host RAM succeeds");

    bool threw = false;
    try {
        auto b_low = inkling_budget(8.0, 1.07, 8192, true);
        b_low.free_host_ram = 1ll * 1024 * 1024 * 1024;
        (void)tona::gpu::inkling::plan_vram(b_low);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    expect(threw, "8 GB with insufficient host RAM throws actionable error");
}

}  // namespace

int main() {
    try {
        test_16gb_full_vram();
        test_12gb_offload_dspark();
        test_8gb_offload_dspark();
        test_insufficient_vram_throws();
        test_host_ram_budget();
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
