// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How the experts of the Ornith family miss a layer's slot cache: a property of the router, measured with the engine's
// hit and miss counters, the same on every card (the card decides what a miss costs, backends/cuda/ornith_price.h).
#pragma once

#include <vector>

namespace tona::qwen35moe {

// Share of the picks that miss with `slots` experts of each layer on the card (counters: misses / (hits + misses))
struct MissPoint {
    int slots;
    double rate;
};

// Sorted by slots; no curve yet means every miss rate is unknown and the cache rule moves nothing
using MissCurve = std::vector<MissPoint>;

}  // namespace tona::qwen35moe
