// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The expert rules that sit in core/experts and that CUDA uses (prefetch_gate.h, price_track.h) next to the one HIP
// uses (cpu_cost.h). Replay: the prefetch rule is fed random inputs and compared with the rule as it was written
// before the move. The two CPU price rules stay different on purpose; the last test pins how.
#include <cstdint>
#include <random>

#include "core/experts/cpu_cost.h"
#include "core/experts/prefetch_gate.h"
#include "core/experts/price_track.h"
#include "testing/test_support.h"

namespace {

void test_prefetch_gate_replay() {
    // The rule of cuda/prefetch_gate.h before the move, written out
    auto old_allow = [](double copy, double cpu, double layer_ms, bool measured, int cpu_keep) {
        if (copy <= 0.0) return true;
        if (cpu_keep != 0 && cpu > 0.0 && copy > 0.5 * cpu) return false;
        if (!measured) return true;
        return copy <= 0.3 * layer_ms;
    };
    std::mt19937 rng(5);
    for (int i = 0; i < 2000; ++i) {
        tona::backend::PrefetchGate g;
        const int nb = 1 + static_cast<int>(rng() % 8);
        const bool measured = rng() % 2;
        const double layer_ms = 0.1 + (rng() % 100) / 50.0;
        if (measured) {
            g.tick(0, nb, 0.0);
            g.tick(1, nb, layer_ms);
        }
        const double copy = (rng() % 40) / 100.0 - 0.02, cpu = (rng() % 80) / 100.0;
        const int keep = static_cast<int>(rng() % 2);
        EXPECT(g.allow(copy, cpu, nb, keep) == old_allow(copy, cpu, g.layer_ms(nb), measured, keep));
    }
}

void test_the_two_cpu_price_rules_differ_on_purpose() {
    tona::backend::PriceTracker t;
    tona::backend::CpuCost cost(100.0, true);
    for (int i = 0; i < 400; ++i) {  // a CPU that runs at a fifth of the calibrated time
        t.observe(20.0, 100.0);
        cost.observe(1, 20.0);
    }
    EXPECT(t.scale() == 1.0);
    EXPECT(cost.us() < 30.0 && cost.us() >= 100.0 * tona::backend::CpuCost::kMin);
    for (int i = 0; i < 40; ++i) t.observe(1000.0, 100.0);  // a loaded CPU: both follow it upward
    for (int i = 0; i < 400; ++i) cost.observe(1, 1000.0);
    EXPECT(t.scale() >= 8.0);
    EXPECT(cost.us() > 100.0 * 4);
}

}  // namespace

int main() {
    return tona::test::run("test_shared_expert_rules", [] {
        test_prefetch_gate_replay();
        test_the_two_cpu_price_rules_differ_on_purpose();
    });
}
