// backend/calibrate_costs.h on a toy backend with a virtual clock: the pass time follows the model of the header (a
// fixed latency, a per-token term, the distinct experts of the tokens, a time per further slot, the scan of each cache
// and a time per token and position, and a single-token term) and the derivation must give those numbers back; a cached
// result is read without a pass.
#include <cmath>
#include <cstdlib>

#include "core/calibrate_costs.h"
#include "testing/fake_backend.h"
#include "testing/test_support.h"

namespace {

using tona::test::FakeBackend;

constexpr double L = 21.8, BETA = 0.5, GAMMA = 0.88, S = 1.7, C = 0.21, A = 0.34, W1 = -3.6, R0 = 1.4, R1 = 0.17;
constexpr int EXPERTS = 256, USED = 8;

double active(int n) { return EXPERTS * (1.0 - std::pow(1.0 - (double)USED / EXPERTS, n)); }

bool near(double got, double want, double rel) { return std::fabs(got - want) <= rel * std::fabs(want); }

double model_ms(int k, int w, const double* pos) {
    double ms = L + BETA * k * w + GAMMA * active(k * w) + S * (k - 1) + (w == 1 ? W1 : 0.0);
    for (int i = 0; i < k; i++) ms += (C + A * w) * pos[i] / 1000.0;
    return ms;
}

tona::backend::CalibrateOptions options(double& clock) {
    tona::backend::CalibrateOptions o;
    o.experts = EXPERTS, o.experts_used = USED;
    o.now = [&clock] { return clock; };
    return o;
}

void on_forward(FakeBackend& be, double& clock) {
    be.on_forward = [&be, &clock](const int* slots, const int* n, int k) {
        double pos[tona::backend::SMAX];
        for (int i = 0; i < k; i++) pos[i] = (double)be.pos_of(slots[i]);
        clock += model_ms(k, n[0], pos) / 1e3;
    };
    be.on_commit = [&clock](int kept, int verified) { clock += kept < verified ? (R0 + R1 * kept) / 1e3 : 0.0; };
}

void test_recovers_the_model() {
    FakeBackend be(false);
    be.max_ctx_ = 8192;
    double clock = 0;
    on_forward(be, clock);
    const tona::backend::PassCosts c = tona::backend::calibrate_pass_costs(be, 32, options(clock));
    const double zero = 0;
    for (int w = 1; w <= tona::backend::BMAX; w++)
        EXPECT(near(c.pass[w], model_ms(1, w, &zero), 0.02) && c.multi[w] == c.pass[w]);
    EXPECT(near(c.multi_slot, S, 0.1));
    EXPECT(near(c.scan_ms, C, 0.05));
    EXPECT(near(c.depth_ms, A, 0.05));
    EXPECT(near(c.reject_ms, R0, 0.05) && near(c.reject_token_ms, R1, 0.05));
    // every slot it used is empty again and the current slot is the one it found
    EXPECT(be.pos_of(0) == 0 && be.pos_of(1) == 0 && be.slot() == 0);
}

// The same derivation in steps (the idle fit of a server): one small unit each, the result equal to the one at once,
// and the slots untouched until the first step
void test_steps() {
    FakeBackend all(false), part(false);
    all.max_ctx_ = part.max_ctx_ = 8192;
    double clock_all = 0, clock_part = 0;
    on_forward(all, clock_all);
    on_forward(part, clock_part);
    const tona::backend::PassCosts once = tona::backend::calibrate_pass_costs(all, 32, options(clock_all));
    tona::backend::CostCalibration job(part, 32, options(clock_part));
    EXPECT(!job.started());
    int steps = 0;
    while (job.step()) steps++, EXPECT(job.started());
    EXPECT(steps > 20);
    const tona::backend::PassCosts& c = job.result();
    for (int w = 1; w <= tona::backend::BMAX; w++) EXPECT(near(c.pass[w], once.pass[w], 1e-9));
    EXPECT(near(c.depth_ms, once.depth_ms, 1e-9) && near(c.scan_ms, once.scan_ms, 1e-9));
}

// Below the depth where the scan is fitted the physical prior stands for it
void test_scan_prior() {
    FakeBackend be(false);
    be.max_ctx_ = 8192;
    double clock = 0;
    on_forward(be, clock);
    tona::backend::CalibrateOptions o = options(clock);
    o.scan_prior_ms = 0.135;
    const tona::backend::PassCosts c = tona::backend::calibrate_pass_costs(be, 32, o);
    EXPECT(c.scan_ms == 0.135);
    EXPECT(c.depth_ms > 0);
}

// A backend whose pass time does not depend on the depth or on the slots gets no depth terms
void test_a_backend_without_depth_gets_none() {
    FakeBackend be(false);
    be.max_ctx_ = 8192;
    double clock = 0;
    be.on_forward = [&](const int*, const int* n, int k) {
        const double zero[tona::backend::SMAX] = {};
        clock += (model_ms(1, k * n[0], zero) - W1) / 1e3;
    };
    const tona::backend::PassCosts c = tona::backend::calibrate_pass_costs(be, 32, options(clock));
    // what is left is the fit absorbing the single-token term of the toy (a fifth of the coefficients of the model
    // above)
    EXPECT(c.depth_ms < 1e-3 && c.scan_ms < 0.1 && c.multi_slot < 1.5);
}

// A second derivation under the same key reads the file: no pass is run and the numbers are the same
void test_cache(const std::string& dir) {
    ::setenv("XDG_CACHE_HOME", dir.c_str(), 1);
    int passes = 0;
    const auto run = [&] {
        FakeBackend be(false);
        be.max_ctx_ = 8192;
        double clock = 0;
        on_forward(be, clock);
        auto inner = be.on_forward;
        be.on_forward = [&](const int* s, const int* n, int k) { inner(s, n, k), passes++; };
        tona::backend::CalibrateOptions o = options(clock);
        o.cache_key = 0x1234;
        return tona::backend::calibrate_pass_costs(be, 32, o);
    };
    const tona::backend::PassCosts first = run();
    const int after_first = passes;
    const tona::backend::PassCosts second = run();
    EXPECT(after_first > 0 && passes == after_first);
    for (int w = 1; w <= tona::backend::BMAX; w++) EXPECT(near(second.pass[w], first.pass[w], 1e-4));
    EXPECT(near(second.scan_ms, first.scan_ms, 1e-4) && near(second.depth_ms, first.depth_ms, 1e-4));
    EXPECT(near(second.reject_ms, first.reject_ms, 1e-4) && near(second.reject_token_ms, first.reject_token_ms, 1e-4));
}

}  // namespace

int main() {
    return tona::test::run("calibrate_costs", [] {
        test_recovers_the_model();
        test_a_backend_without_depth_gets_none();
        test_steps();
        test_scan_prior();
        tona::test::TempDir dir("calibrate-cache");
        test_cache(dir.path().string());
    });
}
