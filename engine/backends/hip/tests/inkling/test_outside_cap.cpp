// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The context the setup shows (it counts the runtime and the unused arena ends before any start has measured) is never
// above what the engine gives: not on the first start (constants) and not on the second (a stored measure, however
// large). The numbers are calculated with the Inkling planner both sides use.
#include <cstdint>

#include "backends/hip/start_terms.h"
#include "core/memory/start_outside.h"
#include "models/inkling/vram_constants.h"
#include "models/inkling/vram_plan.h"
#include "testing/test_support.h"

namespace {

using tona::inkling::VramBudget;
constexpr int64_t kMiB = int64_t{1} << 20, kGiB = int64_t{1} << 30;

VramBudget budget(int64_t free_vram, int64_t runtime) {
    VramBudget b;
    b.free_vram = free_vram;
    b.reserve = kGiB;
    b.non_expert_weights = 3 * kGiB;
    b.expert_weights = 10 * kGiB;
    b.fixed_buffers = 900 * kMiB;
    b.bytes_per_pos = 10240;
    b.wanted_ctx = 262144;
    b.n_expert = 128;
    b.free_host_ram = 64 * kGiB;
    b.runtime_bytes = runtime;
    return b;
}

void test_shown_is_not_above_given() {
    using tona::backend::kHipLateRuntimeBytes, tona::backend::hip_plan_shortfall_bytes, tona::backend::kHipRuntimeBytes;
    bool some_unclamped_would_fail = false;
    for (const int64_t card_gib : {10, 12, 14, 16}) {
        const int64_t card = card_gib * kGiB;
        const int64_t shown =
            tona::inkling::plan_vram(budget(card, kHipRuntimeBytes + hip_plan_shortfall_bytes(card))).max_ctx;
        // the engine reads the card after its initial probe (kHipRuntimeBytes already includes kHipLateRuntimeBytes)
        const int64_t probe = kHipRuntimeBytes - kHipLateRuntimeBytes;
        const int64_t first = tona::inkling::plan_vram(budget(card - probe, kHipLateRuntimeBytes)).max_ctx;
        EXPECT(shown <= first);
        for (const int64_t stored_mib : {0, 40, 104, 160, 400}) {
            const int64_t counted = static_cast<int64_t>(tona::backend::outside_counted(
                static_cast<uint64_t>(stored_mib * kMiB),
                static_cast<uint64_t>(kHipLateRuntimeBytes + hip_plan_shortfall_bytes(card))));
            const int64_t given = tona::inkling::plan_vram(budget(card - probe - counted, 0)).max_ctx;
            EXPECT(shown <= given);
            const int64_t raw = tona::inkling::plan_vram(budget(card - probe - stored_mib * kMiB, 0)).max_ctx;
            some_unclamped_would_fail |= raw < shown;
        }
    }
    EXPECT(some_unclamped_would_fail);  // the clamp is what keeps the second start from giving less
}

#ifndef _WIN32
// The unused ends of the three arenas, as measured on a 15.92 GiB card (block 31.8 MiB): 86.3 MiB logged with the
// drafter, the fit lowered the context by up to 90 MiB. The term covers them and scales with the card.
void test_arena_shortfall_covers_the_measures() {
    const int64_t card = static_cast<int64_t>(15.92 * static_cast<double>(kGiB)) / 512 * 512;
    const int64_t shortfall = tona::backend::hip_plan_shortfall_bytes(card);
    EXPECT(shortfall >= 90 * kMiB);
    EXPECT(shortfall <= 100 * kMiB);
    EXPECT(tona::backend::hip_plan_shortfall_bytes(2 * card) == 2 * shortfall);
}
#endif

}  // namespace

int main() {
    return tona::test::run("test_outside_cap", [] {
        test_shown_is_not_above_given();
#ifndef _WIN32
        test_arena_shortfall_covers_the_measures();
#endif
    });
}
