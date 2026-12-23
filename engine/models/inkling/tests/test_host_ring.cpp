// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The sizes and the time of the host expert ring (host_ring.h) on the numbers of the 5060 Ti measurement: 70 missing
// experts of 2.28 MB, 2.37 GB missing per pass over an 8.4 GB/s link, 12 layer visits with missing experts.
#include <cmath>
#include <vector>

#include "models/inkling/host_ring.h"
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

}  // namespace

int main() {
    test_parts_follow_the_unit_time();
    test_bytes_fall_with_the_parts();
    test_threshold_from_the_rates();
    test_units_and_tables();
    test_pass_seconds();
    return tona::test::finish("host_ring");
}
