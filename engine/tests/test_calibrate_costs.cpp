// backend/calibrate_costs.h on a toy backend with a virtual clock: the pass time follows
// t0(N) + s (K - 1) + sum_i (a n_i + c) pos_i / 1000 + b (sum_i pos_i - max pos_i) / 1000 and the derivation must give
// those numbers back; a cached result is read without a pass.
#include <cmath>
#include <cstdlib>

#include "backend/calibrate_costs.h"
#include "tests/fake_backend.h"
#include "tests/test_support.h"

namespace {

using tona::test::FakeBackend;

constexpr double T0[tona::backend::BMAX + 1] = {0, 25, 38, 48, 51, 60, 69, 80, 81};
constexpr double SLOT_MS = 2.5, DEPTH_MS = 0.25, SCAN_MS = 0.4, SLOT_DEPTH_MS = 1.6;

bool near(double got, double want, double rel) { return std::fabs(got - want) <= rel * std::fabs(want); }

void test_recovers_the_model() {
    FakeBackend be(false);
    be.max_ctx_ = 8192;
    double clock = 0;
    be.on_forward = [&](const int* slots, const int* n, int k) {
        double ms = SLOT_MS * (k - 1), sum = 0, deepest = 0;
        int total = 0;
        for (int i = 0; i < k; i++) {
            const double pos = (double)be.pos_of(slots[i]);
            total += n[i], ms += (DEPTH_MS * n[i] + SCAN_MS) * pos / 1000.0, sum += pos,
                deepest = std::max(deepest, pos);
        }
        clock += (ms + SLOT_DEPTH_MS * (sum - deepest) / 1000.0 + T0[total]) / 1e3;
    };
    tona::backend::CalibrateOptions o;
    o.now = [&] { return clock; };
    const tona::backend::PassCosts c = tona::backend::calibrate_pass_costs(be, 32, o);
    for (int w = 1; w <= tona::backend::BMAX; w++) EXPECT(near(c.pass[w], T0[w], 0.01) && c.multi[w] == c.pass[w]);
    EXPECT(near(c.multi_slot, SLOT_MS, 0.05));
    EXPECT(near(c.depth_ms, DEPTH_MS, 0.03));
    EXPECT(near(c.scan_ms, SCAN_MS, 0.03));
    EXPECT(near(c.slot_depth_ms, SLOT_DEPTH_MS, 0.03));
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
    EXPECT(c.depth_ms < 1e-6 && c.scan_ms < 1e-6 && c.multi_slot < 1e-6 && c.slot_depth_ms < 1e-6);
}

// A second derivation under the same key reads the file: no pass is run and the numbers are the same
void test_cache(const std::string& dir) {
    ::setenv("XDG_CACHE_HOME", dir.c_str(), 1);
    int passes = 0;
    const auto run = [&] {
        FakeBackend be(false);
        be.max_ctx_ = 8192;
        double clock = 0;
        be.on_forward = [&](const int*, const int* n, int k) {
            int total = 0;
            for (int i = 0; i < k; i++) total += n[i];
            clock += T0[total] / 1e3, passes++;
        };
        tona::backend::CalibrateOptions o;
        o.now = [&] { return clock; };
        o.cache_key = 0x1234;
        return tona::backend::calibrate_pass_costs(be, 32, o);
    };
    const tona::backend::PassCosts first = run();
    const int after_first = passes;
    const tona::backend::PassCosts second = run();
    EXPECT(after_first > 0 && passes == after_first);
    for (int w = 1; w <= tona::backend::BMAX; w++) EXPECT(near(second.pass[w], first.pass[w], 1e-5));
    EXPECT(near(second.multi_slot, first.multi_slot, 1e-5) || first.multi_slot == 0);
}

}  // namespace

int main() {
    return tona::test::run("calibrate_costs", [] {
        test_recovers_the_model();
        test_a_backend_without_depth_gets_none();
        tona::test::TempDir dir("calibrate-cache");
        test_cache(dir.path().string());
    });
}
