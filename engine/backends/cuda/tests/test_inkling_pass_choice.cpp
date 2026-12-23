// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The prefill pass of Inkling on CUDA as a comparison of time (models/inkling/pass_choice.h) on cards of 8, 12 and 16
// GB with the real planner: the buffers of the wide pass cost the experts that its 300 MiB would hold.
#include <cstdint>
#include <vector>

#include "backends/cuda/models/inkling2/ik_vram_plan.h"
#include "models/inkling/pass_choice.h"
#include "testing/test_support.h"

namespace {

constexpr int64_t kMiB = 1ll << 20;
constexpr int kExperts = 128;

// State twice and work buffers per pass: 743 MiB at 512 (231 MiB of work), the wide pass 219 MiB more work and about
// 80 MiB of saved state (measured on the 16 GB card, drafter on)
tona::cuda::IkVramBudget budget(int64_t free_mib, int64_t state_and_work_mib) {
    tona::cuda::IkVramBudget b{};
    b.free_vram = free_mib * kMiB, b.reserve = 768 * kMiB;
    b.dense_weights = 919 * kMiB, b.expert_weights = int64_t{9728} * kMiB;
    b.state_and_work = state_and_work_mib * kMiB;
    b.kv_per_pos = int64_t{18} * 1024, b.wanted_ctx = 65536, b.native_ctx = 262144;
    b.n_expert = kExperts, b.n_layer = 24, b.loop_start = 6, b.loop_end = 18, b.loop_count = 3;
    b.can_map_host = true;
    return b;
}

double missing(int64_t free_mib, int64_t state_and_work_mib) {
    return kExperts - tona::cuda::plan_ik_vram(budget(free_mib, state_and_work_mib)).vram_experts_per_layer;
}

void test_cards_of_8_12_16_gb() {
    for (const int64_t free_mib : {7500, 11500, 15300}) {
        const double narrow = missing(free_mib, 743), wide = missing(free_mib, 743 + 219 + 80);
        EXPECT(wide >= narrow);
        const auto t = tona::inkling::wide_pass_tradeoff(kExperts, narrow, wide, {});
        EXPECT(t.prefill_seconds_saved > 1.0 && t.prefill_seconds_saved < 2.0);  // 17,000 tokens: 10.3 s against 9.0 s
        // 300 MiB are about 4 of 128 experts per layer: a few thousandths of the decode time
        EXPECT(t.decode_seconds_lost < 0.5);
        EXPECT(t.wide_pays);
    }
}

void test_a_hot_loss_keeps_the_narrow_pass() {
    // 40 more experts per layer missing with the wide pass, 1 % of the picks each: the decode loss exceeds the prefill
    // gain
    std::vector<double> steep(kExperts + 1, 1.0);
    for (int n = 0; n <= 100; n++) steep[n] = 0.01 * n;  // every cold expert takes 1 % of the picks
    EXPECT(!tona::inkling::wide_pass_tradeoff(kExperts, 20.0, 60.0, steep).wide_pays);
    EXPECT(tona::inkling::wide_pass_tradeoff(kExperts, 20.0, 21.0, steep).wide_pays);
    // the planner's own limit for the decode loss holds the wide pass back as well
    EXPECT(!tona::inkling::wide_pass_tradeoff(kExperts, 0.0, 12.0, {}).wide_pays);
    // the rates are inputs: a prefill that gains nothing from the wide pass (experts in host RAM wait per chunk) keeps
    // 512
    tona::inkling::PassRates flat;
    flat.prefill_wide = flat.prefill_narrow;
    EXPECT(!tona::inkling::wide_pass_tradeoff(kExperts, 0.0, 0.0, {}, 0.49, flat).wide_pays);
}

}  // namespace

int main() {
    return tona::test::run("test_inkling_pass_choice", [] {
        test_cards_of_8_12_16_gb();
        test_a_hot_loss_keeps_the_narrow_pass();
    });
}
