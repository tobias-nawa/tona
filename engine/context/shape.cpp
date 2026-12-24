// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/shape.h"

#include <algorithm>
#include <cmath>

#include "context/compactor.h"

namespace tona::context {

namespace {

// The growth estimate falls by 1/8 per request so that one large tool output does not set the margin for the whole
// session; a window of eight requests is the span in which a large output still matters.
constexpr size_t kGrowthDecayDiv = 8;

}  // namespace

void ShapeState::observe(size_t raw_tokens, size_t user_tokens) {
    const size_t model_tokens = raw_tokens > user_tokens ? raw_tokens - user_tokens : 0;
    if (last_raw > 0 && model_tokens > last_model) {
        growth = std::max(model_tokens - last_model, growth - growth / kGrowthDecayDiv);
    } else {
        growth -= growth / kGrowthDecayDiv;
    }
    // Mean growth per request: an eighth of the difference, so a large output counts as much as it happens
    const size_t step = raw_tokens > last_raw && last_raw > 0 ? raw_tokens - last_raw : 0;
    mean_growth = mean_growth + step / kGrowthDecayDiv - mean_growth / kGrowthDecayDiv;
    last_raw = raw_tokens;
    last_model = model_tokens;
}

Thresholds derive_thresholds(size_t eff, size_t growth, const CompactParams& p) {
    Thresholds t;
    if (eff == 0) return t;
    const double e = static_cast<double>(eff);
    const double g = std::clamp(static_cast<double>(growth), 1.0, e / 4.0);
    double trigger = e - g;
    if (p.trigger > 0.0) {
        trigger = std::min(trigger, p.trigger * e);
    } else {
        if (p.reliable_fill_tokens > 0) trigger = std::min(trigger, static_cast<double>(p.reliable_fill_tokens));
        if (p.client_compact_tokens > 0) {
            trigger = std::min(trigger, static_cast<double>(p.client_compact_tokens) - g);
        }
    }
    // Below the head and the verbatim tail a compaction cannot free anything
    trigger = std::max(trigger, (p.summary_frac + p.tail_frac) * e);
    trigger = std::min(trigger, e - g);
    const double mask = p.mask_trigger > 0.0 ? std::min(trigger, p.mask_trigger * e) : trigger;
    const double n = std::max(1.0, std::sqrt(2.0 * mask / (g * std::max(p.batch_weight, 0.01))));
    t.trigger = static_cast<size_t>(trigger);
    t.mask_trigger = static_cast<size_t>(mask);
    t.target = static_cast<size_t>(std::max(mask - n * g, p.tail_frac * mask));
    t.hard = static_cast<size_t>(e - g);
    t.growth = static_cast<size_t>(g);
    t.client = p.client_compact_tokens;
    t.turns = static_cast<size_t>(n);
    return t;
}

}  // namespace tona::context
