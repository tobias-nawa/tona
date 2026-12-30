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

inline constexpr MissCurve kQwen4ExpMissCurve{{12, 0.7014}, {40, 0.3868},  {69, 0.2496},
                                              {99, 0.1616}, {139, 0.0784}, {200, 0.0087}};

// Qwen4-35B-A3B Q4_K_M on the RTX 5060 Ti 16 GB, head off, whole cache, 2026-12-24: the step at code 2K was 22.9, 18.3,
// 15.0 and 14.6 ms at 40, 70, 108 and 131 slots (decode 43.7, 54.6, 66.6 and 68.5 tok/s, one token per pass). The curve
// is what the rule's step price needs to reproduce them: (step - resident) / pick time, with the resident time from the
// weights at the reference device rate and the pick time from the picks at the host copy rate the engine measured on
// the card (14.15 GB/s). Beyond the last point it runs straight to zero misses at all experts.
inline constexpr MissCurve kQwen4A3bMissCurve{{40, 0.2279}, {70, 0.1128}, {108, 0.0304}, {131, 0.0204}};

}  // namespace tona
