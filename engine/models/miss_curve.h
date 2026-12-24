// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How the experts of a model miss a layer's slot cache: a property of the router and the prompts, replayed from one
// routing trace at every slot count (tools/cache_sim/curve.py) and checked against the engine's hit and miss counters;
// the card decides what a miss costs (backends/cuda/cache_rule/moe_price.h).
#pragma once

#include <vector>

namespace tona {

// Share of the distinct experts a layer needs in a pass that miss with `slots` experts of each layer on the card
struct MissPoint {
    int slots;
    double rate;
};

// Sorted by slots; no curve yet means every miss rate is unknown and the cache rule moves nothing
using MissCurve = std::vector<MissPoint>;

}  // namespace tona
