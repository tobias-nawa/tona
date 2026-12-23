// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The prefill pass of Inkling on CUDA as a comparison of time: the wide pass prefills faster but its buffers and its
// saved state take card memory, so more experts wait in host RAM; the narrow pass keeps them. Both costs are time over
// one typical request, so the choice is the smaller total, not a threshold.
#pragma once

#include <algorithm>
#include <vector>

#include "models/inkling/vram_plan.h"

namespace tona::inkling {

// Prefill rates measured with the drafter on the 16 GB NVIDIA card (ABBA, 17,000 prompt tokens, 2026-12-23): the
// narrow pass (512) against the wide one (1,024), tok/s of the prefill alone
inline constexpr double kCudaPrefillRateNarrow = 1649.0;
inline constexpr double kCudaPrefillRateWide = 1889.0;
// Decode rate of the same card with every expert resident (2026-11-30 forward measurement at 512 context, without the
// drafter, so the answer time is an upper bound and the loss of missing experts is counted high)
inline constexpr double kCudaDecodeRate = 74.0;
// The request the comparison is made for: the prompt length of the prefill measurement and an answer of 1,000 tokens
inline constexpr double kTypicalPromptTokens = 17000.0;
inline constexpr double kTypicalAnswerTokens = 1000.0;

struct PassTradeoff {
    double prefill_seconds_saved = 0.0;  // of the typical request, wide against narrow
    double decode_seconds_lost = 0.0;    // experts missing with the wide pass that the narrow pass keeps
    bool wide_pays = false;
};

// `missing_narrow` and `missing_wide`: routed experts per layer in host RAM under each pass. `cold_share`: the share of
// the router's picks on the coldest n experts of a layer (pick_order.h); empty counts every expert the same. The loss
// per share of picks is the one the context rule uses (the budget's loss_per_missing_share, default
// kLossPerMissingShare); the wide pass also has to keep the decode loss it causes inside the planner's own limit
// (kContextLossShare).
inline PassTradeoff wide_pass_tradeoff(int n_expert, double missing_narrow, double missing_wide,
                                       const std::vector<double>& cold_share,
                                       double loss_per_missing_share = kLossPerMissingShare) {
    PassTradeoff t;
    t.prefill_seconds_saved =
        kTypicalPromptTokens / kCudaPrefillRateNarrow - kTypicalPromptTokens / kCudaPrefillRateWide;
    const double extra_picks = std::max(0.0, detail::cold_share_at(cold_share, n_expert, missing_wide) -
                                                 detail::cold_share_at(cold_share, n_expert, missing_narrow));
    const double decode_share_lost = loss_per_missing_share * extra_picks;
    t.decode_seconds_lost = decode_share_lost * kTypicalAnswerTokens / kCudaDecodeRate;
    t.wide_pays = t.prefill_seconds_saved > t.decode_seconds_lost && decode_share_lost <= kContextLossShare;
    return t;
}

}  // namespace tona::inkling
