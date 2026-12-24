// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>

#include "core/memory/drafter_choice.h"
#include "models/drafter_gain.h"
#include "models/qwen4exp/drafter_gain_data.h"
#include "testing/test_support.h"

using namespace tona::backend;

namespace {

constexpr int kAll = 200;  // 200 slots hold every pick; the misses of a step cost 80 ms at 0 slots and fall in a line

StepPrice plain_price() {
    return {[](int slots) { return 20.0 + 80.0 * std::max(0, kAll - slots) / 200.0; }, 0.002};
}

void test_ratio_is_reproduced_at_the_measured_slots() {
    const tona::DrafterGain g{5, 5.0, 3.0, 80, "test"};
    const StepPrice p = plain_price(), d = drafter_price(p, kAll, g);
    EXPECT(std::fabs(d.step_ms(80) - 3.0 * p.step_ms(80) / 5.0) < 1e-9);
    EXPECT(std::fabs(d.cold_ms_per_cell - 0.002 / 5.0) < 1e-12);
}

void test_fewer_slots_widen_the_pass() {
    const tona::DrafterGain g{5, 5.0, 3.0, 80, "test"};
    const StepPrice p = plain_price(), d = drafter_price(p, kAll, g);
    const double ratio_80 = d.step_ms(80) * 5.0 / p.step_ms(80), ratio_20 = d.step_ms(20) * 5.0 / p.step_ms(20);
    EXPECT(ratio_20 > ratio_80);
    EXPECT(std::fabs(d.step_ms(kAll) * 5.0 / p.step_ms(kAll) - 1.0) < 1e-9);  // no misses: a pass costs a plain step
}

void test_net_gain_only_entry_keeps_the_gain() {
    const tona::DrafterGain g{1, 1.4, 1.0, 100, "test"};
    const StepPrice p = plain_price(), d = drafter_price(p, kAll, g);
    for (int s : {20, 60, 150}) EXPECT(std::fabs(p.step_ms(s) / d.step_ms(s) - 1.4) < 1e-9);
}

void test_the_head_loses_where_it_costs_the_slots() {
    const tona::DrafterGain g{5, 5.0, 3.0, 80, "test"};
    const StepPrice p = plain_price(), d = drafter_price(p, kAll, g);
    EXPECT(drafter_keeps(d.step_ms(95), p.step_ms(95)));  // equal slots: the head wins
    EXPECT(d.step_ms(25) < p.step_ms(25));                // and still at few slots, here
    EXPECT(!drafter_keeps(2.0 * p.step_ms(95), p.step_ms(95)));
}

void test_coder_entry_reproduces_the_measured_net_factor() {
    // Measured at equal slots (80): plain against head is 1.70 on code up to 1.84 after the split hits
    const StepPrice p = plain_price(), d = drafter_price(p, kAll, tona::kQwen4ExpDrafterGain);
    const double net = p.step_ms(80) / d.step_ms(80);
    EXPECT(net > 1.70 && net < 1.84);
}

void test_sparse_cold_reads_are_shared_by_the_pass() {
    const tona::DrafterGain g{5, 5.0, 3.0, 80, "test"};
    StepPrice p = plain_price();
    p.cold_cell_cap = 2052;
    const StepPrice d = drafter_price(p, kAll, g);
    EXPECT(d.cold_cell_cap == 2052);
    EXPECT(std::fabs(d.cold_ms_per_cell - 0.0004) < 1e-12);  // the 5 tokens of a pass read them once
}

void test_inside_the_margin_the_head_stays() {
    EXPECT(drafter_keeps(10.4, 10.0));   // 4% slower
    EXPECT(!drafter_keeps(10.6, 10.0));  // 6% slower
}

}  // namespace

int main() {
    return tona::test::run("drafter_choice", [] {
        test_ratio_is_reproduced_at_the_measured_slots();
        test_fewer_slots_widen_the_pass();
        test_net_gain_only_entry_keeps_the_gain();
        test_the_head_loses_where_it_costs_the_slots();
        test_coder_entry_reproduces_the_measured_net_factor();
        test_sparse_cold_reads_are_shared_by_the_pass();
        test_inside_the_margin_the_head_stays();
    });
}
