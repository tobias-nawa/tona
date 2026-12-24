// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The embedded MTP head of the Ornith family (models/drafter_gain.h), the code class. Only the net gain is measured
// (server decode 174.6 tok/s against plain 123.8 at 18,000 context); the pass is not separated into tokens and
// widening, so the ratio is 1 and the gain does not change with the slots.
#pragma once

#include "models/drafter_gain.h"

namespace tona {

inline constexpr DrafterGain kQwen35MoeDrafterGain{
    1, 174.6 / 123.8, 1.0, 150,
    "research/measurements/2026-11-29-cuda-5060ti-promote-ornith-coder.md (Ornith, MTP against plain, code workload)"};

}  // namespace tona
