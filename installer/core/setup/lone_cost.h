// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a short chat pays for the agents of the setup on CUDA: its decode price at the placement the engine's rule makes
// for `agents` conversations (with the expert slots the second chat's reserve takes), against the fastest start of one
// agent. The price function is the start's own (core/memory/cache_rule.h price_of), so the setup and the start agree.
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "backends/cuda/kv_plan.h"
#include "core/memory/cache_choice.h"
#include "core/plan.h"

namespace tona::install {

struct LoneCost {
    double base_ms = 0.0;  // the fastest start of one agent at the base context (drafter on or off), per token
    double ms = 0.0;       // a short chat in the start of `agents` agents
    // The share of decode speed a short chat gives up against the base, as the rule counts it (cache_rule.h: the price
    // may reach base_ms / (1 - loss_share))
    double loss() const { return ms > 0.0 ? 1.0 - base_ms / ms : 0.0; }
};

// The pieces of one rule start: its choice and the limits the choice's planner reads, which the second chat's step
// is varied in. `choice` holds references to the input it was built from, which the caller keeps alive.
struct RuleStart {
    tona::backend::CacheChoiceInput choice;
    bool head = false;
    tona::cuda::OffloadLimits* limits = nullptr;
};

// The price of a short chat in `many` against the base of `one`; empty where `many` has no placement
std::optional<LoneCost> lone_cost_of(const RuleStart& one, const RuleStart& many, int agents, int64_t asked);

// The Ornith and the Coder (Qwen4 family) on CUDA; empty for any other model, where the engine has no price
std::optional<LoneCost> lone_cost(const Settings& s, int agents, int64_t asked);

// The default number of agents of a Settings with the cost counted: the largest up to `wanted` with which a short chat
// stays inside kContextLossShare of the fastest one-agent start, else one fewer; `have` is the count the context allows
int agents_within_loss(const Settings& s, int have);

// True where `agents` conversations cost a short chat more than kContextLossShare against one agent's start
bool agents_cost_too_much(const Settings& s, int agents);

// A plain sentence where `s.seqs` agents slow a short chat by more than the share, empty otherwise
std::string agents_cost_note(const Settings& s);

}  // namespace tona::install
