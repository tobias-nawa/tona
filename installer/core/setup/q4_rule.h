// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The context the engine's cache rule gives on CUDA for the card and the agents of the setup, for the models that have
// the rule (the Ornith family and the Qwen4 family; backends/cuda/cache_rule/cache_choice.h), with the MTP head as a
// variant of it where the setup turned the head on. The number the setup writes and shows is the one the engine would
// plan.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "backends/cuda/plan.h"
#include "core/plan.h"
#include "core/setup/lone_cost.h"
#include "core/setup/q4_files.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::install {

const Q4File* q4_file_of(const std::string& model);
tona::Hparams q4_hparams(const Q4File& f);
// What Qwen4ExpModel::plan() sums from the tensor directory
tona::WeightPlan q4_weights(const Q4File& f, const tona::Hparams& h);

// The card as the engine's start has it for this setup, and the rates its kernels read at
struct CardTerms {
    tona::cuda::OffloadLimits limits;  // max_ctx is the request, enable_mtp follows the setup's drafter
    double device_bytes_per_s = 0.0;
    double read_bytes_per_s = 0.0;  // mapped host memory read by a kernel
    double copy_bytes_per_s = 0.0;
    // The engine's startup reserve follows the free memory the card turns out to have; empty without a known total
    std::function<size_t(size_t)> reserve_at;
    size_t whole_card = 0;  // the free memory when nothing else holds any: the top of the range the setup knows
};
CardTerms card_terms(const Settings& s, int agents, int64_t asked);

// The Qwen4 family's rule with the head as a variant, as the engine's start picks it (q4_cache.h). The setup does not
// show it yet: with the head its context is not monotone in the card (see cache_rule_applies).
int64_t q4_rule_ctx(const Settings& s, const Q4File& f, int agents, int64_t asked);

// What a short chat pays for `agents` conversations against the fastest one-agent start (lone_cost.h)
std::optional<LoneCost> q4_lone_cost(const Settings& s, const Q4File& f, int agents, int64_t asked);

// True where the setup shows the context the engine's rule gives
bool cache_rule_applies(const std::string& backend, const std::string& model);

// The largest context up to `asked` per agent for `agents` conversations with the context left on auto; with the
// context set by number the engine keeps it (placement only), so `asked` comes back unchanged
int64_t cache_rule_ctx(const Settings& s, int agents, int64_t asked);

}  // namespace tona::install
