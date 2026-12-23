// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A second process holds graphics memory while Inkling starts on a 16,311 MiB NVIDIA card (measured: 4 GiB held left
// 11,616 MiB free, 8 GiB held left 7,520 MiB). The free figure already excludes what the other process holds, so the
// reserve stays the floor and the plan keeps the rest for experts and cache; with too little memory the refusal names
// the reserve as its own number.
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

#include "backends/cuda/models/inkling2/ik_vram_plan.h"
#include "backends/cuda/plan.h"
#include "testing/test_support.h"

namespace {

constexpr int64_t kMiB = 1ll << 20;
constexpr int64_t kCard = 16311 * kMiB;

tona::cuda::IkVramBudget budget(int64_t free_mib, int64_t reserve) {
    tona::cuda::IkVramBudget b{};
    b.free_vram = free_mib * kMiB, b.reserve = reserve;
    b.dense_weights = 919 * kMiB, b.expert_weights = int64_t{9728} * kMiB;  // 9.5 GiB of routed experts
    b.state_and_work = 743 * kMiB;
    b.kv_per_pos = int64_t{18} * 1024, b.wanted_ctx = 65536, b.native_ctx = 262144;
    b.n_expert = 128, b.n_layer = 24, b.loop_start = 6, b.loop_end = 18, b.loop_count = 3;
    b.can_map_host = true;
    return b;
}

void test_held_memory_keeps_the_floor() {
    tona::test::unset_env("TONA_VRAM_RESERVE_MB");
    tona::test::unset_env("TONA_VRAM_RESERVE_ADAPTIVE");
    tona::test::unset_env("TONA_DETERMINISTIC");
    for (const int64_t free_mib : {11616, 7520}) {
        const auto reserve = static_cast<int64_t>(
            tona::cuda::cuda_startup_reserve_bytes(static_cast<size_t>(free_mib * kMiB), kCard, false, false));
        EXPECT(reserve == 768 * kMiB);  // the headless floor, not the 4,877 or 7,923 MiB of the held memory
        const auto plan = tona::cuda::plan_ik_vram(budget(free_mib, reserve));
        EXPECT(plan.max_ctx == 65536);
        // What the plan uses stays inside the free memory less the reserve
        EXPECT(plan.vram_expert_bytes + (919 + 743) * kMiB + plan.max_ctx * 18 * 1024 <= (free_mib - 768) * kMiB);
    }
    const auto at_7520 = tona::cuda::plan_ik_vram(budget(7520, 768 * kMiB));
    const auto at_11616 = tona::cuda::plan_ik_vram(budget(11616, 768 * kMiB));
    EXPECT(at_11616.vram_experts_per_layer > at_7520.vram_experts_per_layer);  // less held: more experts on the card
}

void test_refusal_names_the_reserve() {
    try {
        tona::cuda::plan_ik_vram(budget(1200, 768 * kMiB));
        EXPECT(false);
    } catch (const std::runtime_error& e) {
        const std::string what = e.what();
        EXPECT(what.find("the reserve for the other programs is 768 MiB") != std::string::npos);
        EXPECT(what.find("1200 MiB are free") != std::string::npos);
    }
}

}  // namespace

int main() {
    return tona::test::run("test_inkling_cuda_held", [] {
        test_held_memory_keeps_the_floor();
        test_refusal_names_the_reserve();
    });
}
