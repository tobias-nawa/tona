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

void ShapeState::observe(size_t raw_tokens) {
    if (last_raw > 0 && raw_tokens > last_raw) {
        growth = std::max(raw_tokens - last_raw, growth - growth / kGrowthDecayDiv);
    } else {
        growth -= growth / kGrowthDecayDiv;
    }
    last_raw = raw_tokens;
}

Thresholds derive_thresholds(size_t eff, size_t growth, const CompactParams& p) {
    Thresholds t;
    if (eff == 0) return t;
    const double e = static_cast<double>(eff);
    const double g = std::clamp(static_cast<double>(growth), 1.0, e / 4.0);
    const double trigger = std::min(e - g, p.trigger * e);
    const double mask = std::min(trigger, p.mask_trigger * e);
    const double n = std::max(1.0, std::sqrt(2.0 * mask / (g * std::max(p.batch_weight, 0.01))));
    t.trigger = static_cast<size_t>(trigger);
    t.mask_trigger = static_cast<size_t>(mask);
    t.target = static_cast<size_t>(std::max(mask - n * g, p.tail_frac * mask));
    t.turns = static_cast<size_t>(n);
    return t;
}

}  // namespace tona::context
