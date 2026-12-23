// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The prefill pass of Inkling on CUDA as a comparison of time (models/inkling/pass_choice.h) on cards of 8, 12 and 16
// GB with the real planner: the buffers of the wide pass cost the experts that its 300 MiB would hold.
#include <cmath>
#include <cstdint>
#include <vector>

#include "backends/cuda/models/inkling2/ik_host_path.h"
#include "backends/cuda/models/inkling2/ik_vram_plan.h"
#include "models/inkling/host_read_price.h"
#include "models/inkling/host_ring_plan.h"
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

tona::inkling::HostReadShape shape() {
    tona::inkling::HostReadShape s;
    s.n_layer = 24, s.loop_start = 6, s.loop_end = 18, s.loop_count = 3, s.n_expert = kExperts, s.n_used = 8;
    s.dense_bytes = 919 * kMiB;
    s.layer_expert_bytes.assign(24, int64_t{9728} * kMiB / 24);
    return s;
}

// the decode share lost under the placement the planner leaves with `state_and_work_mib` of buffers
double loss(int64_t free_mib, int64_t state_and_work_mib, const std::vector<double>& cold = {}) {
    const auto fn = tona::inkling::make_decode_loss(shape(), 448e9, 5.3e9, cold);
    return fn(tona::cuda::plan_ik_vram(budget(free_mib, state_and_work_mib)).vram_experts_by_layer);
}

void test_cards_of_8_12_16_gb() {
    for (const int64_t free_mib : {7500, 11500, 15300}) {
        const double narrow = loss(free_mib, 743), wide = loss(free_mib, 743 + 219 + 80);
        EXPECT(wide >= narrow);
        const auto t = tona::inkling::pass_tradeoff(narrow, wide);
        EXPECT(t.prefill_seconds_saved > 1.0 && t.prefill_seconds_saved < 2.0);  // 17,000 tokens: 10.3 s against 9.0 s
        // 300 MiB are about 4 of 128 outer experts per layer: a small part of the decode time
        EXPECT(t.decode_seconds_lost < 0.5);
        // the wide pass pays unless its added loss passes the planner's own limit (a card of 12 GB with most of the
        // experts already missing loses 3.5 % more with it)
        EXPECT(t.wide_pays ==
               (t.prefill_seconds_saved > t.decode_seconds_lost && wide - narrow <= tona::inkling::kContextLossShare));
    }
}

void test_a_hot_loss_keeps_the_narrow_pass() {
    // a loss that the wide pass adds above the planner's own limit holds it back, whatever the prefill gain
    EXPECT(!tona::inkling::pass_tradeoff(0.0, 0.2).wide_pays);
    // a loss that costs more seconds over the answer than the prefill saves (1.3 s) keeps 512 as well
    tona::inkling::PassRates long_answer;
    long_answer.answer_tokens = 20000.0;
    EXPECT(!tona::inkling::pass_tradeoff(0.0, 0.02, long_answer).wide_pays);
    EXPECT(tona::inkling::pass_tradeoff(0.0, 0.001).wide_pays);
    // the rates are inputs: a prefill that gains nothing from the wide pass (experts in host RAM wait per chunk) keeps
    // 512
    tona::inkling::PassRates flat;
    flat.prefill_wide = flat.prefill_narrow;
    EXPECT(!tona::inkling::pass_tradeoff(0.0, 0.0, flat).wide_pays);
}

// The FP8 attention copies count against the context when every expert is resident, and stay only where they pay
void test_fp8_copies_are_counted_and_priced() {
    tona::cuda::IkVramBudget b = budget(17000, 743 + 219 + 80);
    b.wanted_ctx = 262144;
    const auto base = tona::cuda::plan_ik_vram(b);  // all experts resident, the context is cut by the card
    EXPECT(base.vram_experts_per_layer == kExperts);
    b.dense_fp8_bytes = 595 * kMiB;
    // no speed gain known: the copies would cost context, so they stay out and the context stays
    EXPECT(!tona::cuda::plan_ik_vram(b).fp8_dense);
    EXPECT(tona::cuda::plan_ik_vram(b).max_ctx == base.max_ctx);
    // a gain larger than the context share they cost keeps them, with the context counted without them
    b.fp8_prefill_gain = 0.5;
    const auto kept = tona::cuda::plan_ik_vram(b);
    EXPECT(kept.fp8_dense);
    EXPECT(kept.max_ctx < base.max_ctx && kept.vram_experts_per_layer == kExperts);
    // a gain smaller than that share does not
    b.fp8_prefill_gain = 0.05;
    EXPECT(!tona::cuda::plan_ik_vram(b).fp8_dense);
    // a card with room for them and the whole context (24 GB and more) keeps them whatever the gain
    b.free_vram = 24000 * kMiB, b.fp8_prefill_gain = 0.0;
    const auto roomy = tona::cuda::plan_ik_vram(b);
    EXPECT(roomy.fp8_dense && roomy.max_ctx == b.wanted_ctx);
}

tona::inkling::RingShape ring_shape() {
    tona::inkling::RingShape s;
    s.n_layer = 24, s.loop_start = 6, s.loop_end = 18, s.loop_count = 3, s.n_expert = kExperts;
    s.layer_bytes.assign(24, int64_t{9728} * kMiB / 24);
    s.tensor_bytes.assign(24, int64_t{9728} * kMiB / 24 / 2);
    s.pass_compute_seconds = 1024 / 1889.0;
    return s;
}

// The pass choice has a price for the host experts on every path: ring on or off, link measured or not. A path
// without the ring prices the direct reads (never 0, never an empty hook), and a rate that could not be measured keeps
// the narrow pass.
void test_pass_choice_prices_every_host_path() {
    // the ring is on by default (the whole prefill gain of the experts in host RAM depends on it)
    EXPECT(tona::cuda::kIkHostRingDefault);
    EXPECT(tona::cuda::ik_host_ring_enabled());
    const std::vector<int> narrow(24, 100), wide(24, 96);
    for (const bool ring_on : {false, true}) {
        for (const double rate : {0.0, 8.4e9}) {
            tona::cuda::IkVramBudget b = budget(8000, 743);
            tona::cuda::ik_set_host_path(ring_shape(), b, rate, rate, ring_on);
            EXPECT(static_cast<bool>(b.ring_copy_seconds));
            const tona::inkling::PassRates r = tona::cuda::ik_pass_rates(b, narrow, wide);
            EXPECT(r.ring_copy_wide > r.ring_copy_narrow && r.ring_copy_narrow > 0.0);
            EXPECT(static_cast<bool>(b.ring_bytes) == ring_on);  // no ring, no bytes for it
            if (!ring_on) EXPECT(r.exposed_share == 1.0);
            // a measured rate prices the missing bytes of a pass exactly; an unmeasured one so high that 512 stays
            const double missing = tona::inkling::missing_bytes_per_pass(ring_shape(), wide);
            if (rate > 0.0) EXPECT(std::fabs(r.ring_copy_wide * rate / missing - 1.0) < 1e-9);
            if (rate == 0.0) EXPECT(r.ring_copy_wide > 1000.0);  // priced as unmeasured, never as free
        }
    }
    // direct reads are not hidden by the compute: the same bytes at the same rate cost more than the ring's copy
    tona::cuda::IkVramBudget on = budget(8000, 743), off = on;
    tona::cuda::ik_set_host_path(ring_shape(), on, 8.4e9, 8.4e9, true);
    tona::cuda::ik_set_host_path(ring_shape(), off, 8.4e9, 8.4e9, false);
    const auto rates_on = tona::cuda::ik_pass_rates(on, narrow, wide),
               rates_off = tona::cuda::ik_pass_rates(off, narrow, wide);
    EXPECT(tona::inkling::prefill_seconds(rates_off, 1889.0, 1024, rates_off.ring_copy_wide) >
           tona::inkling::prefill_seconds(rates_on, 1889.0, 1024, rates_on.ring_copy_wide));
    // a budget that never set its host path (an empty hook) is priced as unmeasured, not called
    const tona::cuda::IkVramBudget bare = budget(8000, 743);
    EXPECT(tona::cuda::ik_pass_rates(bare, narrow, wide).ring_copy_wide > 1000.0);
}

}  // namespace

int main() {
    return tona::test::run("test_inkling_pass_choice", [] {
        test_cards_of_8_12_16_gb();
        test_a_hot_loss_keeps_the_narrow_pass();
        test_fp8_copies_are_counted_and_priced();
        test_pass_choice_prices_every_host_path();
    });
}
