// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a decode step of the Ornith family costs by the expert slots of each layer and by the KV cells that are read
// over the link (core/memory/cache_rule.h takes the result). The slots are an LRU cache of the experts: the share of
// the router's picks that miss depends on how many experts a layer keeps, a property of the model measured by the
// engine's hit and miss counters, not of the card. The card enters through the rates: the memory read rate for the step
// with everything resident and the link rate for what misses and for the cells past the head.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "core/memory/cache_rule.h"
#include "models/qwen35moe/miss_curve.h"

namespace tona::cuda {

using qwen35moe::MissCurve;
using qwen35moe::MissPoint;

// Sorted by slots. From the last point to all experts the rate falls to 0 in a line; below the first point the first
// segment goes on (never above 1)
inline double miss_rate(const MissCurve& curve, int slots, int n_expert) {
    if (slots >= n_expert || curve.empty()) return 0.0;
    std::vector<MissPoint> knots = curve;
    knots.push_back({n_expert, 0.0});
    size_t i = 0;
    while (i + 2 < knots.size() && slots > knots[i + 1].slots) i++;
    const MissPoint &lo = knots[i], &hi = knots[i + 1];
    const double at = lo.rate + (hi.rate - lo.rate) * (slots - lo.slots) / std::max(1, hi.slots - lo.slots);
    return std::clamp(at, 0.0, 1.0);
}

struct StepShape {
    double pick_bytes = 0;      // expert bytes the picks of one token read (experts_per_token)
    double dense_bytes = 0;     // device weights every token reads
    double device_bytes_s = 0;  // the card's memory read rate that a decode pass reaches
    double host_bytes_s = 0;    // what a kernel reads from mapped host memory (measured at the start, 0: unknown)
    int n_expert = 0;
    int64_t kv_row = 0;  // bytes of one cell of all attention layers
};

// The price of a step: all picks served by the card, plus the missing ones over the link; and a cell past the head. A
// link that was not measured makes every miss and every cold cell cost a lot, so nothing is moved out for context.
inline backend::StepPrice step_price(const StepShape& s, MissCurve curve) {
    const double host = s.host_bytes_s > 0 ? s.host_bytes_s : 1e6;
    const double resident_ms = (s.pick_bytes + s.dense_bytes) / s.device_bytes_s * 1e3;
    const double pick_ms = s.pick_bytes / host * 1e3;
    return {[=, c = std::move(curve)](int slots) { return resident_ms + pick_ms * miss_rate(c, slots, s.n_expert); },
            static_cast<double>(s.kv_row) / host * 1e3};
}

}  // namespace tona::cuda
