// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the setup says about a second agent for the models the engine plans with choose_seq_step
// (backends/cuda/kv_plan.h): the Ornith family, the Coder, Bolt and Kolibri on CUDA. The planners are the engine's own;
// the numbers are the shipped files' (q4_files.h, bolt_files.h, kolibri_files.h from tools/model_geometry.py).
#pragma once

#include <string>

#include "core/plan.h"
#include "core/setup/ornith_plan.h"  // ornith_rule_ctx: the setup includes this one header for both rules

namespace tona::install {

// "with N agents: two chats at the same time" or "... take turns", the engine's case at its start for the card and the
// agents of the setup; empty for one agent, for another backend and for a model the engine plans without the rule
std::string second_chat_note(const std::string& backend, const Settings& s);

// True where the engine's start counts one full cache for the first conversation and only a first step for each further
// one (choose_seq_step); false where every agent holds a full cache in the plan (HIP, Inkling, Ministral)
bool kv_is_stepped(const std::string& backend, const std::string& model);

// How many full caches the plan counts for `agents` conversations: 1 where kv_is_stepped, else `agents`
int kv_full_copies(const std::string& backend, const std::string& model, int agents);

}  // namespace tona::install
