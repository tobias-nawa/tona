// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sampled nucleus walk over parallel-drafter candidate slots (DFlash2): applies the request's temperature, top_k,
// top_p, and optional watermark at each slot so speculative verification uses exact Leviathan rejection sampling
// min(1, p(x) / q(x)) + residual draw instead of greedy-draft acceptance p(x) (vLLM #71419).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <vector>

#include "server/sampling.h"

namespace tona::server {

struct SampleWalkCtx {
    Sampling smp;
    std::mt19937_64& rng;
    // Optional hook invoked on each slot's draft distribution before sampling (e.g. watermark weighting)
    std::function<void(Dist&)> before_sample;
    // Optional hook invoked with each sampled token (e.g. advancing a watermark cursor)
    std::function<void(int32_t)> after_sample;
    std::vector<Dist>& qd;
    std::vector<float>& probs;
    // Set to true once a slot draws a non-mode token: subsequent parallel backbone slots were conditioned on the mode
    // trajectory rather than the sampled branch, so their confidence is discounted for width planning.
    bool branched = false;
};

// Builds a nucleus-filtered draft distribution over cand[0..k-1] with scores[0..k-1], samples one token, records the
// realized distribution in ctx.qd and its unwatermarked peak mass (discounted after a branch point) in ctx.probs, and
// returns the chosen candidate index in [0, k).
inline int pick_cand_sampled(const int32_t* cand, const float* scores, size_t k, SampleWalkCtx& ctx) {
    Dist q = make_dist_rows(scores, k, [&](size_t j) { return cand[j]; }, ctx.smp);
    // Capture unwatermarked peak mass and mode token before mark_dist reweights q (mark_dist does not keep q.p sorted
    // and can push q.p[0] to 0 on red-listed tokens). Under Leviathan rejection sampling, min(1, D(x)/Q(x)) tracks
    // model alignment rather than Q(x_sampled), so peak mass avoids chopping the draft block on valid tail draws.
    const float peak = q.p.empty() ? 0.0f : (float)q.p[0];
    const int32_t mode_tok = q.tok.empty() ? cand[0] : q.tok[0];
    if (ctx.before_sample) ctx.before_sample(q);
    const int32_t tok = sample(q, ctx.rng);
    int chosen = 0;
    for (size_t j = 0; j < k; j++) {
        if (cand[j] == tok) {
            chosen = (int)j;
            break;
        }
    }
    ctx.probs.push_back(ctx.branched ? peak * 0.5f : peak);
    if (tok != mode_tok) ctx.branched = true;
    ctx.qd.push_back(std::move(q));
    if (ctx.after_sample) ctx.after_sample(tok);
    return chosen;
}

}  // namespace tona::server
