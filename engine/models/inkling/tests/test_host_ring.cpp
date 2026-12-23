// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The sizes and the time of the host expert ring (host_ring.h) on the numbers of the 5060 Ti measurement: 70 missing
// experts of 2.28 MB, 2.37 GB missing per pass over an 8.4 GB/s link, 12 layer visits with missing experts.
#include <cmath>
#include <vector>

#include "models/inkling/host_ring.h"
#include "models/inkling/host_ring_plan.h"
#include "models/inkling/pass_choice.h"
#include "testing/test_support.h"

namespace {

using namespace tona::inkling;

void test_parts_follow_the_unit_time() {
    const double copy = ring_copy_seconds(2.37e9, 8.4e9);
    EXPECT(ring_parts(copy, 12) == 3);                        // measured t_unit
    EXPECT(ring_parts(copy, 12, kRingUnitSeconds / 2) == 6);  // half the unit time: more parts
    EXPECT(ring_parts(copy, 12, kRingUnitSeconds * 2) == 2);  // twice: fewer
    EXPECT(ring_parts(0.0, 12) == 1);                         // nothing to copy: one part
    EXPECT(ring_parts(copy, 0) == 1);                         // no visit with missing experts
}

void test_bytes_fall_with_the_parts() {
    EXPECT(ring_bytes(0, 4, 2.28e6) == 0.0);  // no expert missing: nothing is allocated
    const double whole = ring_bytes(71, 1, 2.28e6), quarter = ring_bytes(71, 4, 2.28e6);
    EXPECT(std::fabs(whole / 1048576.0 - 308.8) < 0.5);   // 2 x 154.4 MiB measured
    EXPECT(std::fabs(quarter / 1048576.0 - 78.4) < 0.5);  // 2 x 39.2 MiB measured
    EXPECT(ring_bytes(71, 16, 2.28e6) < quarter);
}

void test_threshold_from_the_rates() {
    // uniform share: the missing count cancels, tokens = n_expert x direct / (copy x n_used)
    EXPECT(ring_min_tokens(70, 128, 8, 10e9, 8.4e9) == 20);
    // the picks of the missing experts are few (share 0.15): reading them directly pays up to more tokens
    EXPECT(ring_min_tokens(44, 128, 8, 10e9, 8.4e9, 0.15) == 44);
    EXPECT(ring_min_tokens(44, 128, 8, 3.5e9, 8.4e9, 0.15) == 16);  // a slower direct read: the ring pays sooner
    EXPECT(ring_min_tokens(0, 128, 8, 10e9, 8.4e9) == 1);
}

// For every link rate the engine measures, its ring is never larger than the ring the plan reserved for the slowest
// link
void test_engine_ring_never_exceeds_the_reserved_one() {
    const double eb = 2.28e6, missing_bytes = 2.37e9;
    const int most_missing = 71;
    const size_t visits = 12;
    const int planned =
        ring_parts(ring_copy_seconds(missing_bytes, 6.0e9), visits);  // the slowest link the plan assumes
    const double reserved = ring_bytes(most_missing, planned, eb);
    for (double link = 2.0e9; link <= 60.0e9; link *= 1.25) {
        const int measured = ring_parts(ring_copy_seconds(missing_bytes, link), visits);
        EXPECT(ring_bytes(most_missing, ring_parts_used(measured, planned), eb) <= reserved);
    }
    EXPECT(ring_parts_used(1, 3) == 3 && ring_parts_used(5, 3) == 5 && ring_parts_used(0, 0) == 1);
}

void test_units_and_tables() {
    const std::vector<int> missing(12, 70);
    EXPECT(ring_units(missing, 1) == (size_t)24);
    EXPECT(ring_units(missing, 4) == (size_t)96);
    EXPECT(std::fabs(ring_table_bytes(96, 128) / 1024.0 - 192.0) < 0.5);
}

void test_pass_seconds() {
    const double copy = ring_copy_seconds(2.37e9, 8.4e9);
    // widths 512 and 1,024 at the all-resident rate 1,889 tok/s
    EXPECT(std::fabs(ring_pass_seconds(1024, 1889.0, copy) - 0.711) < 0.01);
    EXPECT(ring_pass_seconds(1024, 1889.0, copy) / 1024 < ring_pass_seconds(512, 1889.0, copy) / 512);
}

RingShape shape() {
    RingShape s;
    s.n_layer = 24, s.loop_start = 6, s.loop_end = 18, s.loop_count = 3, s.n_expert = 128;
    s.layer_bytes.assign(24, 128 * 3'000'000);
    s.tensor_bytes.assign(24, 128 * 2'280'000);
    return s;
}

void test_need_follows_the_missing_experts() {
    const RingShape s = shape();
    EXPECT(ring_need(s, std::vector<int>(24, 128), 8.4e9).bytes == 0);  // all resident: no ring, no copy
    const RingNeed a = ring_need(s, std::vector<int>(24, 100), 8.4e9);
    const RingNeed b = ring_need(s, std::vector<int>(24, 60), 8.4e9);
    EXPECT(a.bytes > 0 && a.copy_seconds > 0.0);
    EXPECT(b.copy_seconds > a.copy_seconds);  // more missing: more to copy
    EXPECT(b.parts >= a.parts);               // the longer the copy, the more parts the overhead budget allows
    EXPECT(ring_need(s, std::vector<int>(24, 100), 0.0).parts == 1);  // unmeasured link: one part, no copy time
}

void test_ring_copy_narrows_the_gain_of_the_wide_pass() {
    PassRates plain;
    PassRates ringed = plain;
    ringed.ring_copy_narrow = 0.28, ringed.ring_copy_wide = 0.28;
    // the same copy per pass: the wide pass has half the passes, so it saves more with the ring than without
    EXPECT(pass_tradeoff(0.0, 0.0, ringed).prefill_seconds_saved >
           pass_tradeoff(0.0, 0.0, plain).prefill_seconds_saved);
    // a wide placement that misses more experts copies more per pass: its saving falls
    ringed.ring_copy_wide = 2.0;
    EXPECT(pass_tradeoff(0.0, 0.0, ringed).prefill_seconds_saved <
           pass_tradeoff(0.0, 0.0, plain).prefill_seconds_saved);
}

}  // namespace

int main() {
    test_need_follows_the_missing_experts();
    test_ring_copy_narrows_the_gain_of_the_wide_pass();
    test_parts_follow_the_unit_time();
    test_bytes_fall_with_the_parts();
    test_threshold_from_the_rates();
    test_engine_ring_never_exceeds_the_reserved_one();
    test_units_and_tables();
    test_pass_seconds();
    return tona::test::finish("host_ring");
}
