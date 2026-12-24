// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The MTP head of the Coder (models/drafter_gain.h), the code class: the Coder's purpose is code, and the start cannot
// know the text of the next request. Prose gains less (net 1.24 against 1.70 at 80 slots), so this value is the
// optimistic one for the head.
#pragma once

#include "models/drafter_gain.h"

namespace tona {

// Chain of 5 drafts: 73.5 ms per pass and 4.38 accepted drafts per pass (5.38 tokens) against a plain step of 24.4 ms
// (41.0 tok/s) at 80 slots, RTX 5060 Ti 16 GB, context 18,000
inline constexpr DrafterGain kQwen4ExpDrafterGain{
    5, 5.38, 73.5 / 24.4, 80,
    "research/measurements/2026-11-29-cuda-5060ti-promote-ornith-coder.md (Coder, MTP chain, code workload)"};

}  // namespace tona
