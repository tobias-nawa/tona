// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The measured miss curve of Ornith-1.5-35B Q4_K_M (miss_curve.h): the share of the picks of a decode pass whose expert
// is not in the card's slots of its layer. Source: the counters of the engine's backend bench (decode, one sequence,
// no MTP, int8 KV, 4,000-token prompt, 128 tokens, 3 repeats, 16 GB card, 2026-12-24), picks = 40 layers x 8 experts
// per token. 12, 40 and 70 slots: steady state (repeats 1 and 2); 99 and 139 slots: the cold first repeat, which is the
// larger of the two (0.114 against 0.102 and 0.080 against 0.028), because a real turn starts cold. The placement
// decision is the same with either (research/measurements/2026-12-24-miss-curve.md).
#pragma once

#include "models/qwen35moe/miss_curve.h"

namespace tona::qwen35moe {

inline constexpr MissCurve kOrnithMissCurve{{12, 0.485}, {40, 0.275}, {70, 0.157}, {99, 0.114}, {139, 0.080}};

}  // namespace tona::qwen35moe
