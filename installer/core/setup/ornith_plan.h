// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The context of the Ornith family on CUDA that the engine's cache rule gives for the card and the agents of the setup
// (backends/cuda/cache_rule/ornith_cache.h), so the number the setup writes and shows is the one the engine would plan.
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "core/plan.h"
#include "core/setup/lone_cost.h"
#include "models/qwen35moe/miss_curve_data.h"

namespace tona::install {

// True where the engine plans the cache of this model on this backend with the rule
bool ornith_rule_applies(const std::string& backend, const std::string& model);

// The largest context up to `asked` per agent for `agents` conversations with the context left on auto; with the
// context set by number the engine keeps it (placement only), so `asked` comes back unchanged
int64_t ornith_rule_ctx(const Settings& s, int agents, int64_t asked,
                        const tona::qwen35moe::MissCurve& curve = tona::qwen35moe::kOrnithMissCurve);

// What a short chat pays for `agents` conversations against the fastest one-agent start (lone_cost.h)
std::optional<LoneCost> ornith_lone_cost(const Settings& s, int agents, int64_t asked);

// "two chats at the same time" or "two chats take turns" for the agents of the setup, from the function the engine
// calls at its start (kv_plan.h choose_seq_step); empty where the engine does not plan this model with it or with one
// agent
std::string ornith_second_chat_note(const std::string& backend, const Settings& s);

}  // namespace tona::install
