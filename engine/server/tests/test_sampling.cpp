// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sampling distributions: temperature, top_k, top_p, the window below the maximum, draws and the residual draw of
// speculative sampling (server/sampling.h).
#include <cmath>
#include <random>
#include <vector>

#include "server/draft_walk.h"
#include "server/sampling.h"
#include "testing/test_support.h"

using tona::server::Dist;
using tona::server::Sampling;

namespace {

double sum(const Dist& d) {
    double s = 0;
    for (double p : d.p) s += p;
    return s;
}

bool close_to(double a, double b, double tol = 1e-9) { return std::fabs(a - b) <= tol; }

Sampling smp(float t, int top_k = 0, float top_p = 1) {
    Sampling s;
    s.temperature = t, s.top_k = top_k, s.top_p = top_p;
    return s;
}

void test_softmax_order_and_window() {
    const float lg[5] = {0.0f, 2.0f, 1.0f, -100.0f, 2.0f};
    const Dist d = tona::server::make_dist(lg, 5, smp(1.0f));
    // The token 30 * T below the maximum drops out; equal logits keep the lower token first
    EXPECT(d.tok.size() == 4 && d.tok[0] == 1 && d.tok[1] == 4 && d.tok[2] == 2 && d.tok[3] == 0);
    EXPECT(close_to(sum(d), 1.0));
    const double z = 2 * std::exp(0.0) + std::exp(-1.0) + std::exp(-2.0);
    EXPECT(close_to(d.p[0], 1 / z) && close_to(d.p[2], std::exp(-1.0) / z));
    EXPECT(close_to(d.prob(2), d.p[2]) && d.prob(3) == 0 && d.prob(99) == 0);
}

void test_temperature() {
    const float lg[3] = {3.0f, 2.0f, 1.0f};
    const Dist hot = tona::server::make_dist(lg, 3, smp(5.0f)), cold = tona::server::make_dist(lg, 3, smp(0.1f));
    EXPECT(cold.p[0] > 0.999 && hot.p[0] < 0.5);
    EXPECT(close_to(sum(hot), 1.0) && close_to(sum(cold), 1.0));
}

void test_top_k_and_top_p() {
    const float lg[4] = {3.0f, 2.0f, 1.0f, 0.0f};
    const Dist k = tona::server::make_dist(lg, 4, smp(1.0f, 2));
    EXPECT(k.tok.size() == 2 && k.tok[0] == 0 && k.tok[1] == 1 && close_to(sum(k), 1.0));
    EXPECT(tona::server::make_dist(lg, 4, smp(1.0f, 10)).tok.size() == 4);  // top_k above the vocabulary
    const Dist full = tona::server::make_dist(lg, 4, smp(1.0f));
    // top_p keeps the smallest prefix reaching the mass, at least one token
    const Dist p = tona::server::make_dist(lg, 4, smp(1.0f, 0, 0.8f));
    double acc = 0;
    size_t n = 0;
    while (acc < 0.8) acc += full.p[n++];
    EXPECT(p.tok.size() == n && close_to(sum(p), 1.0));
    const Dist one = tona::server::make_dist(lg, 4, smp(1.0f, 0, 0.01f));
    EXPECT(one.tok.size() == 1 && close_to(one.p[0], 1.0));
}

void test_rows_and_argmax() {
    const float lg[4] = {9.0f, 1.0f, 5.0f, 3.0f};
    // Row 0 is unused: its high logit must not set the maximum or become a candidate
    const Dist d =
        tona::server::make_dist_rows(lg, 4, [](size_t i) { return i == 0 ? -1 : (int32_t)(100 + i); }, smp(1.0f));
    EXPECT(d.tok.size() == 3 && d.tok[0] == 102 && d.prob(100) == 0);
    EXPECT(tona::server::argmax(lg, 4) == 0);
    const float tie[3] = {1.0f, 2.0f, 2.0f};
    EXPECT(tona::server::argmax(tie, 3) == 1);
}

void test_sample_follows_the_distribution() {
    const float lg[3] = {std::log(0.6f), std::log(0.3f), std::log(0.1f)};
    const Dist d = tona::server::make_dist(lg, 3, smp(1.0f));
    std::mt19937_64 rng(1234);
    int n[3] = {0, 0, 0};
    constexpr int N = 20000;
    for (int i = 0; i < N; i++) n[tona::server::sample(d, rng)]++;
    EXPECT(close_to(n[0] / (double)N, 0.6, 0.02) && close_to(n[1] / (double)N, 0.3, 0.02) &&
           close_to(n[2] / (double)N, 0.1, 0.02));
    std::mt19937_64 a(5), b(5);
    EXPECT(tona::server::sample(d, a) == tona::server::sample(d, b));  // same seed, same token
}

void test_sample_skips_a_token() {
    const float lg[3] = {2.0f, 1.0f, 0.0f};
    const Dist d = tona::server::make_dist(lg, 3, smp(1.0f));
    std::mt19937_64 rng(9);
    bool hit = false;
    for (int i = 0; i < 500; i++) hit |= tona::server::sample(d, rng, 0) == 0;
    EXPECT(!hit);
    const float one[1] = {1.0f};
    const Dist single = tona::server::make_dist(one, 1, smp(1.0f));
    EXPECT(tona::server::sample(single, rng, 0) == 0);  // nothing left to draw: the first token
}

void test_residual_draw() {
    const float lg[2] = {0.0f, 0.0f};
    const Dist p = tona::server::make_dist(lg, 2, smp(1.0f));  // 0.5 / 0.5
    Dist q;
    q.tok = {0}, q.p = {1.0};  // the draft was token 0 with certainty
    std::mt19937_64 rng(3);
    // max(0, p - q) leaves only token 1
    for (int i = 0; i < 200; i++) EXPECT(tona::server::sample_residual(p, rng, q) == 1);
    // p == q: nothing is left, so the draw falls back to p
    int zero = 0;
    for (int i = 0; i < 400; i++) zero += tona::server::sample_residual(p, rng, p) == 0;
    EXPECT(zero > 100 && zero < 300);
}

// Verifies that pick_cand_sampled + Leviathan rejection sampling preserves the exact target distribution D even when
// Q is truncated by top_k / top_p and differs from D, and beats greedy acceptance D(argmax).
void test_nucleus_walk_distribution_identity() {
    const float target_lg[6] = {2.1f, 1.9f, 1.4f, 0.7f, 0.1f, -2.0f};
    const float draft_lg[6] = {2.0f, 1.85f, 1.55f, 0.5f, -0.3f, -2.5f};
    const int32_t cand[6] = {0, 1, 2, 3, 4, 5};
    const Sampling target_s = smp(0.8f, 5, 0.95f);
    const Sampling draft_s = smp(0.8f, 4, 0.85f);
    const Dist D = tona::server::make_dist(target_lg, 6, target_s);
    const Dist Q_ref = tona::server::make_dist_rows(draft_lg, 6, [&](size_t j) { return cand[j]; }, draft_s);
    EXPECT(Q_ref.tok.size() <= 4 && Q_ref.prob(5) == 0.0);

    std::mt19937_64 rng(2026);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    int counts[6] = {};
    int accepted = 0;
    constexpr int N = 50000;
    for (int i = 0; i < N; i++) {
        std::vector<Dist> qd;
        std::vector<float> probs;
        tona::server::SampleWalkCtx ctx{draft_s, rng, {}, {}, qd, probs};
        const int r = tona::server::pick_cand_sampled(cand, draft_lg, 6, ctx);
        const int32_t x = cand[r];
        const Dist& Q = qd.back();
        int32_t out = x;
        if (uni(rng) * Q.prob(x) < D.prob(x))
            accepted++;
        else
            out = tona::server::sample_residual(D, rng, Q);
        counts[out]++;
    }
    double expected_acc = 0.0;
    for (int t = 0; t < 6; t++) {
        EXPECT(close_to(counts[t] / (double)N, D.prob(t), 0.015));
        expected_acc += std::min(D.prob(t), Q_ref.prob(t));
    }
    EXPECT(close_to(accepted / (double)N, expected_acc, 0.015));
    EXPECT(expected_acc > D.prob(cand[0]) + 0.25);
}

// Verifies watermark reweighting preserves unwatermarked peak mass in ctx.probs and tracks non-mode draws in branched.
void test_nucleus_walk_watermark_and_branch() {
    const float sc[3] = {2.0f, 1.5f, -5.0f};
    const int32_t cand[3] = {10, 20, 30};
    const Sampling s = smp(1.0f, 3, 0.95f);
    const Dist raw = tona::server::make_dist_rows(sc, 3, [&](size_t j) { return cand[j]; }, s);
    std::mt19937_64 rng(77);
    std::vector<Dist> qd;
    std::vector<float> probs;
    int32_t seen_after = -1;
    // Simulate a watermark that zeros the top-1 token (cand[0] == 10), forcing a draw of cand[1] == 20.
    tona::server::SampleWalkCtx ctx{
        s,
        rng,
        [](Dist& q) {
            q.p[0] = 0.0;
            q.p[1] = 1.0;
            if (q.p.size() > 2) q.p[2] = 0.0;
        },
        [&](int32_t tok) { seen_after = tok; },
        qd,
        probs,
    };
    const int r = tona::server::pick_cand_sampled(cand, sc, 3, ctx);
    EXPECT(r == 1 && seen_after == 20 && ctx.branched);
    EXPECT(probs.size() == 1 && close_to(probs[0], raw.p[0], 1e-6) && probs[0] > 0.5f);
    EXPECT(qd.size() == 1 && close_to(qd[0].prob(20), 1.0) && close_to(qd[0].prob(10), 0.0));
    // Subsequent slot after a branch point discounts the peak mass by 0.5 for parallel-drafter width planning
    (void)tona::server::pick_cand_sampled(cand, sc, 3, ctx);
    EXPECT(probs.size() == 2 && close_to(probs[1], 0.5 * raw.p[0], 1e-6));
}

}  // namespace

int main() {
    return tona::test::run("test_sampling", [] {
        test_softmax_order_and_window();
        test_temperature();
        test_top_k_and_top_p();
        test_rows_and_argmax();
        test_sample_follows_the_distribution();
        test_sample_skips_a_token();
        test_residual_draw();
        test_nucleus_walk_distribution_identity();
        test_nucleus_walk_watermark_and_branch();
    });
}
