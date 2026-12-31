// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The prefill pass of Inkling on CUDA as a comparison of time (models/inkling/pass_choice.h) on cards of 8, 12 and 16
// GB with the real planner: the buffers of the wide pass cost the experts that its 300 MiB would hold.
#include <cmath>
#include <cstdint>
#include <vector>

#include "backends/cuda/host_rows_switch.h"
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
        // 300 MiB are about 4 of 128 outer experts per layer; the answer seconds they cost grow with the loss the
        // placement already has (the rate is decode * (1 - loss)), and are zero where every expert is resident
        EXPECT(t.decode_seconds_lost >= 0.0);
        EXPECT((narrow == 0.0 && wide == 0.0) == (t.decode_seconds_lost == 0.0));
        // the wide pass pays when the prefill seconds it saves are more than the answer seconds it costs
        EXPECT(t.wide_pays == (t.prefill_seconds_saved > t.decode_seconds_lost));
    }
}

void test_a_hot_loss_keeps_the_narrow_pass() {
    // a loss that the wide pass adds costs answer seconds: 20 % of the decode time on 1,000 tokens (13.5 s at 74 tok/s)
    // is 3.4 s, more than the 1.3 s of prefill it saves
    EXPECT(!tona::inkling::pass_tradeoff(0.0, 0.2).wide_pays);
    // the same added share costs more seconds where the placement already loses much: the rate is decode * (1 - loss)
    const auto high = tona::inkling::pass_tradeoff(0.60, 0.65);
    const auto low = tona::inkling::pass_tradeoff(0.0, 0.05);
    EXPECT(high.decode_seconds_lost > 5.0 * low.decode_seconds_lost);
    EXPECT(std::fabs(high.decode_seconds_lost - 1000.0 / 74.0 * (1.0 / 0.35 - 1.0 / 0.40)) < 1e-9);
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

// Measured with the drafter on the 16 GB card, 4 GiB held, 20,905 prompt tokens, ABBA (two starts per width): prefill
// 20.2 s at 512 (40 of 128 outer experts per layer in VRAM, 2.99 GB in host RAM) and 15.4 s at 1,024 (31 of 128, 3.30
// GB), link 14.2 GB/s, direct read 12.9 GB/s. The core layers (6 to 17) keep all 128. The formula's prefill seconds
// must be within 15 % of the measured ones (a larger gap would mean wrong inputs), and at THESE placements and a
// uniform pick profile the wide pass pays. This is the price formula, not the engine's choice: the engine plans for
// the wanted context (262,144) with the shipped cold-share profile, where the wide pass adds 2.65 to 2.98 % of decode
// loss at this card, and the rule that it must stay within kContextLossShare (kContextLossShare) decides there.
void test_measured_pair_with_experts_in_host_ram() {
    constexpr int64_t kLayerBytes = 362'000'000;  // 12 outer layers x 88/128 x 362 MB = 2.99 GB
    tona::inkling::RingShape s = ring_shape();
    s.layer_bytes.assign(24, kLayerBytes), s.tensor_bytes.assign(24, kLayerBytes / 2);
    std::vector<int> narrow(24, 128), wide(24, 128);
    for (int l = 0; l < 24; l++)
        if (l < 6 || l >= 18) narrow[(size_t)l] = 40, wide[(size_t)l] = 31;
    tona::cuda::IkVramBudget b = budget(8000, 743);
    tona::cuda::ik_set_host_path(s, b, 14.2e9, 12.9e9, true);
    tona::inkling::PassRates r = tona::cuda::ik_pass_rates(b, narrow, wide);
    r.prompt_tokens = 20905.0;
    const double narrow_s = tona::inkling::prefill_seconds(r, r.prefill_narrow, r.pass_narrow, r.ring_copy_narrow);
    const double wide_s = tona::inkling::prefill_seconds(r, r.prefill_wide, r.pass_wide, r.ring_copy_wide);
    EXPECT(std::fabs(narrow_s / 20.2 - 1.0) < 0.15);
    EXPECT(std::fabs(wide_s / 15.4 - 1.0) < 0.15);
    // the loss of the wide placement: the same uniform shape as the planner's (cold-share profile left out)
    tona::inkling::HostReadShape h = shape();
    h.layer_expert_bytes.assign(24, kLayerBytes);
    const auto loss_of = tona::inkling::make_decode_loss(h, 448e9, 12.9e9 * tona::inkling::kDecodeBandwidthShare);
    const auto t = tona::inkling::pass_tradeoff(loss_of(narrow), loss_of(wide), r);
    EXPECT(t.wide_pays);
    EXPECT(t.prefill_seconds_saved > t.decode_seconds_lost);  // at these placements the wide pass pays, by about 1 s
}

// The decode price of host experts follows the one switch of the staged row read: on by default, and a faster read
// (a larger share of the measured rate) than the direct kernels
void test_decode_price_follows_the_rows_switch() {
    EXPECT(tona::cuda::kHostRowsDefault);
    EXPECT(tona::cuda::host_rows_enabled());
    EXPECT(tona::inkling::decode_host_share(false) == tona::inkling::kDecodeBandwidthShare);
    EXPECT(tona::inkling::decode_host_share(true) > tona::inkling::decode_host_share(false));
    // the ratio of the two shares is the ratio of the host parts of the measured width-1 pass (13.1 ms of it resident)
    EXPECT(std::fabs(tona::inkling::decode_host_share(true) / tona::inkling::decode_host_share(false) -
                     (24.31 - 13.1) / (20.68 - 13.1)) < 1e-12);
}

void test_ring_parts_gets_post_loop_shared() {
    tona::cuda::IkVramBudget b = budget(11600, 743 + 219 + 80);
    b.wanted_ctx = 262144;
    int calls = 0;
    double last_ring_bytes_shared = -1.0;
    double parts_shared = -1.0;
    b.ring_bytes = [&](const std::vector<int>&, double shared) -> int64_t {
        last_ring_bytes_shared = shared;
        ++calls;
        return static_cast<int64_t>(calls) * 64 * kMiB;  // keeps changing across all 4 steps
    };
    b.ring_parts = [&](const std::vector<int>&, double shared) -> int {
        parts_shared = shared;
        return 1;
    };
    const auto p = tona::cuda::plan_ik_vram_at(b);
    const double expected_shared =
        p.max_ctx < b.wanted_ctx ? static_cast<double>(p.max_ctx * b.kv_per_pos + int64_t{4} * 64 * kMiB) : 0.0;
    EXPECT(calls == 4);
    EXPECT(parts_shared == expected_shared);
    EXPECT(parts_shared != last_ring_bytes_shared);
}

}  // namespace

int main() {
    return tona::test::run("test_inkling_pass_choice", [] {
        test_cards_of_8_12_16_gb();
        test_a_hot_loss_keeps_the_narrow_pass();
        test_fp8_copies_are_counted_and_priced();
        test_pass_choice_prices_every_host_path();
        test_measured_pair_with_experts_in_host_ram();
        test_decode_price_follows_the_rows_switch();
        test_ring_parts_gets_post_loop_shared();
    });
}
