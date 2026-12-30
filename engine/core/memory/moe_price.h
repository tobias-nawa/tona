// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a decode step of an expert-offload model costs by the expert slots of each layer and by the KV cells that are
// read over the link (core/memory/cache_rule.h takes the result). The slots are an LRU cache of the experts: the share
// of the router's picks that miss depends on how many experts a layer keeps, a property of the model measured by the
// engine's hit and miss counters, not of the card. The card enters through the rates: the memory read rate for the step
// with everything resident and the link rate for what misses and for the cells past the head.
#pragma once

#include <algorithm>
#include <cstdint>

#include "core/memory/cache_rule.h"
#include "models/inkling/host_read_price.h"
#include "models/miss_curve.h"
#include "models/model_base.h"

namespace tona::backend {

using ::tona::MissCurve;
using ::tona::MissPoint;

// Sorted by slots. From the last point to all experts the rate falls to 0 in a line; below the first point the first
// segment goes on (never above 1)
inline double miss_rate(const MissCurve& curve, int slots, int n_expert) {
    if (slots >= n_expert || curve.empty()) return 0.0;
    const auto point = [&](size_t idx) -> MissPoint {
        return idx < curve.size() ? curve[idx] : MissPoint{n_expert, 0.0};
    };
    size_t i = 0;
    while (i + 1 < curve.size() && slots > point(i + 1).slots) i++;
    const MissPoint lo = point(i), hi = point(i + 1);
    const double at = lo.rate + (hi.rate - lo.rate) * (slots - lo.slots) / std::max(1, hi.slots - lo.slots);
    return std::clamp(at, 0.0, 1.0);
}

struct StepShape {
    double pick_bytes = 0;      // expert bytes the picks of one token read (experts_per_token)
    double dense_bytes = 0;     // device weights every token reads
    double device_bytes_s = 0;  // the card's memory read rate that a decode pass reaches
    double host_bytes_s = 0;    // what a decode pass reaches reading missing experts from host memory (0: unknown)
    double cell_bytes_s = 0;    // what the attention kernel reads of cold cells from host memory (0: as host_bytes_s)
    int n_expert = 0;
    int64_t kv_row = 0;        // bytes of one cell of all attention layers
    double cold_cell_cap = 0;  // most cells one token reads (sparse attention: top-k blocks); 0: full attention
};

// The price of a step: all picks served by the card, plus the missing ones over the link; and a cell past the head. A
// link that was not measured makes every miss and every cold cell cost a lot, so nothing is moved out for context.
inline StepPrice step_price(const StepShape& s, const MissCurve& curve) {
    const double device = s.device_bytes_s > 0 ? s.device_bytes_s : 1e6;
    const double host = s.host_bytes_s > 0 ? s.host_bytes_s : 1e6;
    const double resident_ms = (s.pick_bytes + s.dense_bytes) / device * 1e3;
    const double pick_ms = s.pick_bytes / host * 1e3;
    return {[=, c = curve](int slots) { return resident_ms + pick_ms * miss_rate(c, slots, s.n_expert); },
            static_cast<double>(s.kv_row) / (s.cell_bytes_s > 0 ? s.cell_bytes_s : host) * 1e3, s.cold_cell_cap};
}

// The shape of a step from the weights of the file and the rates of the card: its memory rate (a decode pass reaches
// kDecodeBandwidthShare of it), the rate that copies a missing expert into its slot (host_copy_bytes_per_s: the
// misses of a layer are issued together and overlap, so a miss costs its bytes over the copy rate, checked on the
// card against the per-miss time of the bench in research/measurements/2026-12-24-ornith-miss-curve.md), and the
// rate the attention kernel reads cold cells at (the mapped read rate). Both host rates are measured at the start by
// the engine; the setup takes the link the card reports times a start share.
inline StepShape moe_step_shape(const WeightPlan& wp, int n_expert, size_t kv_row, double device_bytes_s,
                                double host_read_bytes_s, double host_copy_bytes_s) {
    StepShape s;
    s.pick_bytes = static_cast<double>(wp.experts_per_token);
    s.dense_bytes = static_cast<double>(wp.dense);
    s.device_bytes_s = device_bytes_s * inkling::kDecodeBandwidthShare;
    s.host_bytes_s = host_copy_bytes_s;
    s.cell_bytes_s = host_read_bytes_s;
    s.n_expert = n_expert;
    s.kv_row = static_cast<int64_t>(kv_row);
    return s;
}

}  // namespace tona::backend
