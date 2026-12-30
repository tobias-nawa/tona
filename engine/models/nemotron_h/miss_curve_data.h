// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The miss curve of Bolt (nemotron_h) (models/miss_curve.h): the share of the picks of a decode pass whose expert is
// not in the slots of its layer, of 512 experts per layer. Source: replay (tools/cache_sim/curve.py: LRU, every layer
// starts with its most picked experts, as the engine starts from the profile) of the routing trace of 4 cold prompts of
// about 7.8K tokens and 128 new tokens each (378 decode passes, 2026-12-24). The same replay is 1.25 times the engine's
// own count on the same trace (0.066 against 0.0527 weighted over the slot counts of that start).
#pragma once

#include "models/miss_curve.h"

namespace tona {

inline constexpr MissCurve kNemotronHMissCurve{{12, 0.6608},  {40, 0.4150},  {70, 0.3000}, {99, 0.2254},
                                               {144, 0.1375}, {222, 0.0375}, {299, 0.0053}};

}  // namespace tona
