// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The CUDA Inkling planner gives the plan of the shared one (models/inkling/vram_plan.h) at equal free memory, with the
// int8 row of the global visits (18,432 bytes per position) and the drafter's KV counted per position.
#include <cstdint>
#include <cstdio>

#include "backends/cuda/models/inkling2/ik_vram_plan.h"
#include "testing/test_guard.h"

namespace {

int fails = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++fails;
    }
}

constexpr int64_t kMiB = 1024ll * 1024ll;
constexpr int64_t kGiB = 1024ll * kMiB;
constexpr int64_t kRowInt8 = 18432, kRowF16 = 32768, kDrafterRow = 4096;

tona::cuda::IkVramBudget budget(double free_gib, int64_t kv_per_pos, bool dspark) {
    tona::cuda::IkVramBudget b{};
    b.free_vram = (int64_t)(free_gib * (double)kGiB);
    b.reserve = 512 * kMiB;
    b.dense_weights = (int64_t)(1.50 * (double)kGiB);
    b.expert_weights = (int64_t)(9.50 * (double)kGiB);
    b.state_and_work = 900 * kMiB;
    b.drafter_vram = dspark ? 640 * kMiB : 0;
    b.kv_per_pos = kv_per_pos + (dspark ? kDrafterRow : 0);
    b.wanted_ctx = 262144;
    b.native_ctx = 262144;
    b.n_expert = 128;
    b.n_layer = 24;
    b.loop_start = 6;
    b.loop_end = 18;
    b.loop_count = 3;
    return b;
}

tona::inkling::VramPlan shared_plan(const tona::cuda::IkVramBudget& b) {
    tona::inkling::VramBudget s;
    s.free_vram = b.free_vram, s.reserve = b.reserve, s.non_expert_weights = b.dense_weights;
    s.expert_weights = b.expert_weights, s.fixed_buffers = b.state_and_work, s.drafter_bytes = b.drafter_vram;
    s.bytes_per_pos = b.kv_per_pos, s.wanted_ctx = b.wanted_ctx, s.n_expert = b.n_expert;
    return tona::inkling::plan_vram(s);
}

// A card where the whole wanted context does not fit next to all experts gets the offload plan with more context,
// the same as on HIP, not the old all-in plan with a context of a few tens of thousands
void test_same_plan_as_hip() {
    for (const double gib : {7.5, 11.4, 15.2, 23.2}) {
        for (const int64_t row : {kRowF16, kRowInt8}) {
            const auto b = budget(gib, row, true);
            const auto cuda = tona::cuda::plan_ik_vram(b);
            const auto hip = shared_plan(b);
            expect(cuda.max_ctx == hip.max_ctx, "context equals the shared plan");
            expect(cuda.vram_experts_per_layer == hip.vram_experts_per_layer, "experts per layer equal");
            expect(cuda.host_expert_bytes == (int64_t)hip.host_expert_bytes, "host bytes equal");
        }
    }
}

// The int8 row holds at least the positions of the F16 row (1.78 times where the KV share limits the context)
void test_int8_row_gives_more_context() {
    const auto f16 = tona::cuda::plan_ik_vram(budget(11.4, kRowF16, true));
    const auto i8 = tona::cuda::plan_ik_vram(budget(11.4, kRowInt8, true));
    expect(f16.max_ctx >= tona::inkling::kSmallestOfferedCtx, "the smallest offered context comes first");
    expect(i8.max_ctx >= f16.max_ctx && i8.max_ctx < f16.max_ctx * 1.8, "int8 context is at least the F16 one");
    expect(i8.vram_experts_per_layer >= f16.vram_experts_per_layer, "int8 keeps at least as many experts in VRAM");
}

// The drafter's KV grows with the context: the same card holds fewer positions with the drafter than without
void test_drafter_kv_counts_per_position() {
    const auto without = tona::cuda::plan_ik_vram(budget(11.4, kRowInt8, false));
    const auto with = tona::cuda::plan_ik_vram(budget(11.4, kRowInt8, true));
    expect(with.max_ctx < without.max_ctx, "the drafter costs context");
}

}  // namespace

int main() {
    return tona::test::guard("test_inkling_cuda_kv_plan", [] {
        test_same_plan_as_hip();
        test_int8_row_gives_more_context();
        test_drafter_kv_counts_per_position();
        if (fails) return 1;
        std::printf("test_inkling_cuda_kv_plan: all ok\n");
        return 0;
    });
}
