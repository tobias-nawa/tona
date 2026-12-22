// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Context and agents of "auto" from the KV row of the model on the backend (engine/core/memory/kv_rows.h, the table the
// backends' tests read) and from where that cache lives: pinned RAM for the Ornith family on HIP, graphics memory next
// to the weights for CUDA, Inkling and Ministral.
#pragma once

#include <string>
#include <vector>

#include "core/plan.h"

namespace tona::install {

// KV bytes per context position of the model on the backend ("hip", "cuda", "metal"), with the drafter's cache when the
// settings run one that grows with the context. The Coder's row for a model without one.
double kv_bytes_per_pos(const std::string& backend, const std::string& model, const std::string& drafter);

// Conversations the backend runs at once for the model
int kv_max_agents(const std::string& backend, const std::string& model);

// Largest context per agent for the settings (model, RAM, VRAM, agents, drafter), by step: where the cache is in RAM
// the experts stay pinned first (plan_context); where it is in graphics memory, the card keeps the minimum of expert
// slots the engine needs and the cache takes at most its share of the memory. Below kContextFloor only where the card
// cannot hold the floor (the engine lowers the context in that case too).
int plan_kv_context(const std::string& backend, const Settings& s);

// The most agents up to `wanted` for which the card still holds kContextFloor each; at least one
int fit_agents(const std::string& backend, const Settings& s, int wanted);

// A warning when the card cannot hold the floor of the context for the agents set (the engine then starts with less)
std::vector<Note> kv_context_notes(const std::string& backend, const Settings& s);

}  // namespace tona::install
