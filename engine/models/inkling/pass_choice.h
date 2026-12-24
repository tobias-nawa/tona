// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The prefill pass of Inkling on CUDA as a comparison of time: the wide pass prefills faster but its buffers and its
// saved state take card memory, so more experts wait in host RAM; the narrow pass keeps them. Both costs are time over
// one typical request, so the choice is the smaller total, not a threshold.
#pragma once

#include <algorithm>
#include <limits>
#include <vector>

#include "models/inkling/host_ring.h"
#include "models/inkling/vram_constants.h"
#include "models/inkling/vram_plan.h"

namespace tona::inkling {

// Prefill rates measured with the drafter on the 16 GB NVIDIA card (ABBA, 17,000 prompt tokens, 2026-12-23): the
// narrow pass (512) against the wide one (1,024), tok/s of the prefill alone
inline constexpr double kCudaPrefillRateNarrow = 1649.0;
inline constexpr double kCudaPrefillRateWide = 1889.0;
// Decode rate of the same card with every expert resident (2026-11-30 forward measurement at 512 context, without the
// drafter, so the answer time is an upper bound and the loss of missing experts is counted high)
inline constexpr double kCudaDecodeRate = 74.0;
// Prefill speed that the FP8 attention copies give on the RTX 5060 Ti (rate with them over rate without, minus one):
// ABBA at 17,594 prompt tokens, all experts resident, 1,833 and 1,852 tokens/s with the copies against 1,777 and
// 1,777 without, +3.7 % (pairs +3.2 % and +4.2 %); two starts per arm give the sign, not a precise value, and the
// break-even against context lies far above it. Other cards (such as 8 to 18 % named for the 4090) are not measured
// here. The farm built beside the run and its load was not logged. The copies stay on cards whose context is at its
// top whatever this value is.
inline constexpr double kCudaFp8PrefillGain = 0.037;
// The request the comparison is made for: computed prompt tokens per answer token. Measured over the server logs of the
// agent and Lookback harness runs with Inkling (Claude Code and pi sessions, Lookback on and off, 68 sessions with
// 967 requests, one session = the requests from one "new conversation" to the next): the sum of computed prompt tokens
// over the sum of answer tokens (thinking included) has a median of 21.2 per session, quartiles 9.4 and 32.6
// (research/measurements/2026-12-24-computed-per-answer.md). Most of an agent prompt is reused; only the new part is
// computed. The seconds compared scale with the answer length, so the answer is the unit.
inline constexpr double kComputedPerAnswerToken = 21.2;
inline constexpr double kTypicalAnswerTokens = 1000.0;
inline constexpr double kTypicalPromptTokens = kComputedPerAnswerToken * kTypicalAnswerTokens;

// The rates and the request the comparison uses, as inputs: a measurement with experts in host RAM (where the prefill
// of a chunk waits for them, so 512 against 1,024 can have another answer) enters here and changes no code
struct PassRates {
    double prefill_narrow = kCudaPrefillRateNarrow, prefill_wide = kCudaPrefillRateWide;  // tok/s
    double decode = kCudaDecodeRate;                                                      // tok/s
    double prompt_tokens = kTypicalPromptTokens, answer_tokens = kTypicalAnswerTokens;
    // The copy of the missing experts through the device ring (host_ring.h): every prefill pass of a placement with
    // missing experts copies them once, so its prefill takes the exposed share of that copy per pass on top
    // (ring_pass_seconds). Seconds of the link per pass under the narrow and the wide placement (host_ring_plan.h
    // ring_need), 0 when no expert is missing or the link is unmeasured.
    double ring_copy_narrow = 0.0, ring_copy_wide = 0.0;
    int pass_narrow = kCudaDefaultPass, pass_wide = kCudaFullCardPass;
    // share of that time the compute does not hide: the ring's copies overlap it, direct reads of the host block do not
    double exposed_share = kRingExposedShare;
};

// Seconds the prefill of the typical prompt takes with `rate` tok/s of compute in passes of `width` tokens, each pass
// adding the exposed part of its ring copy
inline double prefill_seconds(const PassRates& r, double rate, int width, double copy_seconds) {
    const double passes = r.prompt_tokens / std::max(1, width);
    return r.prompt_tokens / rate + passes * (ring_pass_seconds(0.0, rate, copy_seconds, r.exposed_share));
}

// One prefill pass of `width` tokens at the all-resident rate of its width (the wide rate from the wide pass up)
inline double cuda_pass_compute_seconds(int width) {
    return width / (width >= kCudaFullCardPass ? kCudaPrefillRateWide : kCudaPrefillRateNarrow);
}

// Wide graphs captured at a pass width: 128, 256, ... up to the width (ik_state.cu warm_graphs)
inline int cuda_wide_graph_count(int width) {
    int n = 0;
    for (int w = 128; w <= width; w *= 2) ++n;
    return n;
}

struct PassTradeoff {
    double prefill_seconds_saved = 0.0;  // of the typical request, wide against narrow
    double decode_seconds_lost = 0.0;    // experts missing with the wide pass that the narrow pass keeps
    bool wide_pays = false;
};

// `loss_narrow` and `loss_wide`: the decode share lost under the placement each pass leaves (host_read_price.h
// make_decode_loss over the plan's slots per layer). The lost decode is priced in seconds against the prefill seconds
// saved; the planner's loss limit (kContextLossShare) belongs to the context rule, which starts from the placement of
// the pass chosen here, so a second cap on the pass would count the same loss twice.
inline PassTradeoff pass_tradeoff(double loss_narrow, double loss_wide, const PassRates& rates = {}) {
    PassTradeoff t;
    t.prefill_seconds_saved = prefill_seconds(rates, rates.prefill_narrow, rates.pass_narrow, rates.ring_copy_narrow) -
                              prefill_seconds(rates, rates.prefill_wide, rates.pass_wide, rates.ring_copy_wide);
    // A share `loss` of the decode time is the host read, so the rate is decode * (1 - loss): the seconds of an answer
    // are answer / (decode * (1 - loss)), and the seconds lost are the difference of the two placements (a difference
    // of the shares alone is right only near zero loss)
    const auto answer_seconds = [&](double loss) {
        return rates.answer_tokens / (rates.decode * std::max(std::numeric_limits<double>::epsilon(), 1.0 - loss));
    };
    t.decode_seconds_lost = std::max(0.0, answer_seconds(loss_wide) - answer_seconds(loss_narrow));
    t.wide_pays = t.prefill_seconds_saved > t.decode_seconds_lost;
    return t;
}

}  // namespace tona::inkling
