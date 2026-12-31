// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The drafter of Bolt (models/drafter_gain.h), the code class: net gain of the DFlash decode with the promoted copies
// (102.2 tok/s against plain 59.2), 3.5 tokens per pass; the pass ratio is tokens over net gain.
#pragma once

#include "models/drafter_gain.h"

namespace tona {

inline constexpr DrafterGain kNemotronHDrafterGain{
    3, 3.5, 3.5 / (102.2 / 59.2), 146,
    "research/measurements/2026-11-29-cuda-5060ti-bolt-dflash.md (Bolt, DFlash against plain, code workload)"};

}  // namespace tona
