// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The operations of the Inkling oracle (cpu/ref_inkling_ops.h) on small hand-computed cases: no model, no GPU.
#include <cmath>
#include <vector>

#include "models/inkling/ref/ref_inkling_ops.h"
#include "testing/test_support.h"

namespace ref = tona::ref;

namespace {

bool close_to(double a, double b, double tol = 1e-5) { return std::fabs(a - b) <= tol * (1.0 + std::fabs(b)); }

void test_clip() {
    std::vector<float> x = {3, 4};  // norm 5
    ref::clip_row(x.data(), 2, nullptr, 10.0f);
    EXPECT(close_to(x[0], 3) && close_to(x[1], 4));  // under the threshold: unchanged
    ref::clip_row(x.data(), 2, nullptr, 1.0f);
    EXPECT(close_to(x[0], 0.6) && close_to(x[1], 0.8));
    std::vector<float> y = {1, 1};
    const float scale[2] = {3, 4};
    ref::clip_row(y.data(), 2, scale, 1.0f);  // scaled to (3, 4), then to norm 1
    EXPECT(close_to(y[0], 0.6) && close_to(y[1], 0.8));
}

void test_short_conv() {
    // Two channels, 3 taps, history [t-2, t-1]; weights oldest first; no dynamic taps: (x + conv) / sqrt(4)
    std::vector<float> hist = {1, 10, 2, 20};
    const std::vector<float> x = {3, 30};
    const float w[6] = {1, 2, 3, 0.5f, 0.5f, 0.5f};
    const auto y = ref::short_conv(hist, 3, x, w, nullptr, 0);
    EXPECT(close_to(y[0], (3 + (1 * 1 + 2 * 2 + 3 * 3)) / 2.0));
    EXPECT(close_to(y[1], (30 + 0.5 * (10 + 20 + 30)) / 2.0));
    EXPECT((hist == std::vector<float>{2, 20, 3, 30}));
    // One head over both channels, tap for lag 0 = 1, others 0: adds x again, scale 1/sqrt(7)
    std::vector<float> h2 = {0, 0, 0, 0};
    const float zero_w[6] = {};
    const float dyn[3] = {1, 0, 0};
    const auto z = ref::short_conv(h2, 3, x, zero_w, dyn, 1);
    EXPECT(close_to(z[0], (3 + 3) / std::sqrt(7.0)) && close_to(z[1], (30 + 30) / std::sqrt(7.0)));
}

void test_situ_and_route() {
    EXPECT(close_to(ref::situ(0.0f, 5.0f, 4.0f, 25.0f), 0.0));
    EXPECT(close_to(ref::situ(100.0f, 1000.0f, 4.0f, 25.0f), 4.0 * 25.0));  // both saturate
    // Scores sigmoid(logit): the bias decides the choice, the weight does not contain it
    const ref::Routing r =
        ref::route_sigmoid_eps({0.0f, 0.0f, 2.0f}, std::vector<float>{0.0f, 5.0f, 0.0f}.data(), 2, 0.0f, 8.0f);
    EXPECT((r.experts == std::vector<int>{1, 2}));
    const double s1 = 0.5, s2 = 1.0 / (1.0 + std::exp(-2.0));
    EXPECT(close_to(r.weights[0], s1 / (s1 + s2) * 8.0) && close_to(r.weights[1], s2 / (s1 + s2) * 8.0));
}

void test_depth_mix() {
    // Only cur: one state, weight one, the result is the RMS-normed cur
    const auto m = ref::depth_mix({}, {3.0f, 4.0f}, {1.0f, 0.0f}, 1);
    const double rms = std::sqrt((9.0 + 16.0) / 2.0);
    EXPECT(close_to(m[0][0], 3.0 / rms, 1e-4) && close_to(m[0][1], 4.0 / rms, 1e-4));
    // Two states with scores a and b: the weights follow exp(score / sqrt(d))
    const auto n = ref::depth_mix({{1.0f, 0.0f}}, {0.0f, 1.0f}, {1.0f, 0.0f}, 1);
    const double r1 = std::sqrt(2.0);  // normed {1, 0} = {sqrt2, 0}; normed {0, 1} = {0, sqrt2}
    const double p0 = std::exp(r1 / std::sqrt(2.0)), p1 = 1.0;
    EXPECT(close_to(n[0][0], p0 / (p0 + p1) * r1, 1e-4) && close_to(n[0][1], p1 / (p0 + p1) * r1, 1e-4));
}

void test_attend_rel() {
    // One head, head dim 2, two positions, zero query: logits are the bias minus the sink, plus the sink key at 0
    const std::vector<float> K = {1, 0, 0, 1}, V = {2, 4, 6, 8};
    const float q[2] = {0, 0};
    const float bias[2] = {0.0f, 1.0f};  // distance 0, distance 1
    const float sink = 0.5f;
    const auto o = ref::attend_rel({1, 1, 2, 2, 0, 1}, q, K, V, bias, &sink);
    const double a = std::exp(-0.5), b = std::exp(1.0 - 0.5),
                 c = 1.0;  // position 1 (dist 0), position 0 (dist 1), sink
    const double sum = a + b + c;
    EXPECT(close_to(o[0], (b * 2 + a * 6) / sum) && close_to(o[1], (b * 4 + a * 8) / sum));
    // A window that starts at position 1 sees one position
    const auto w = ref::attend_rel({1, 1, 2, 2, 1, 1}, q, K, V, bias, &sink);
    EXPECT(close_to(w[0], a * 6 / (a + c)));
}

}  // namespace

int main() {
    return tona::test::run("ref_inkling_ops", [] {
        test_clip();
        test_short_conv();
        test_situ_and_route();
        test_depth_mix();
        test_attend_rel();
    });
}
