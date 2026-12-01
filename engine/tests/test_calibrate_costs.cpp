// backend/calibrate_costs.h on a toy backend with a virtual clock: the pass time follows
// t0(N) + s (K - 1) + a sum_i n_i pos_i / 1000 and the derivation must give those numbers back.
#include <cmath>

#include "backend/calibrate_costs.h"
#include "tests/fake_backend.h"
#include "tests/test_support.h"

namespace {

using tona::test::FakeBackend;

constexpr double T0[tona::backend::BMAX + 1] = {0, 25, 38, 48, 51, 60, 69, 80, 81};
constexpr double SLOT_MS = 6.5, DEPTH_MS = 0.55;

bool near(double got, double want, double rel) { return std::fabs(got - want) <= rel * std::fabs(want); }

void test_recovers_the_model() {
    FakeBackend be(false);
    be.max_ctx_ = 8192;
    double clock = 0;
    be.on_forward = [&](const int* slots, const int* n, int k) {
        double ms = T0[0] + SLOT_MS * (k - 1);
        int total = 0;
        double depth = 0;
        for (int i = 0; i < k; i++) total += n[i], depth += n[i] * (double)be.pos_of(slots[i]);
        ms += T0[total] - T0[0] + DEPTH_MS * depth / 1000.0;
        clock += ms / 1e3;
    };
    tona::backend::CalibrateOptions o;
    o.now = [&] { return clock; };
    const tona::backend::PassCosts c = tona::backend::calibrate_pass_costs(be, 32, o);
    for (int w = 1; w <= tona::backend::BMAX; w++) EXPECT(near(c.pass[w], T0[w], 0.01) && c.multi[w] == c.pass[w]);
    EXPECT(near(c.multi_slot, SLOT_MS, 0.02));
    EXPECT(near(c.depth_ms, DEPTH_MS, 0.05));
    // every slot it used is empty again and the current slot is the one it found
    EXPECT(be.pos_of(0) == 0 && be.pos_of(1) == 0 && be.slot() == 0);
}

void test_a_backend_without_depth_gets_none() {
    FakeBackend be(false);
    be.max_ctx_ = 8192;
    double clock = 0;
    be.on_forward = [&](const int*, const int* n, int k) {
        int total = 0;
        for (int i = 0; i < k; i++) total += n[i];
        clock += T0[total] / 1e3;
    };
    tona::backend::CalibrateOptions o;
    o.now = [&] { return clock; };
    const tona::backend::PassCosts c = tona::backend::calibrate_pass_costs(be, 32, o);
    EXPECT(c.depth_ms < 1e-6 && c.multi_slot < 1e-6);
}

}  // namespace

int main() {
    return tona::test::run("calibrate_costs", [] {
        test_recovers_the_model();
        test_a_backend_without_depth_gets_none();
    });
}
