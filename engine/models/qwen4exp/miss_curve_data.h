// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The miss curve of the Qwen4 family on the qwen4exp backend (models/miss_curve.h): the share of the picks of a decode
// pass whose expert is not in the slots of its layer. Source: replay (tools/cache_sim/curve.py: LRU, every layer starts
// with its most picked experts, as the engine starts from the profile) of the routing trace of the Coder IQ1_M with its
// MTP head, 4 cold prompts of about 3,950 tokens and 128 new tokens each (202 decode passes, 2026-12-24), 10 experts
// per token. The method is 1.15 to 1.25 times the engine's own counts on Ornith and Bolt traces; no engine count of the
// Coder exists yet.
#pragma once

#include "models/miss_curve.h"

namespace tona {

inline const MissCurve kQwen4ExpMissCurve{{12, 0.7014}, {40, 0.3868},  {69, 0.2496},
                                          {99, 0.1616}, {139, 0.0784}, {200, 0.0087}};

}  // namespace tona
