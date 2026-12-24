// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The second conversation on a Mac, for the models whose planes grow in steps (Ornith, Bolt): the setup counts one
// cache at the full context and, per further agent, the first step the engine's rule picks and the state of the model.
// The arithmetic is the engine's start (core/memory/unified_second_chat.h); the state comes from the model's own layout
// (models/<arch>/slot_state.h), the numbers of the shipped files from ornith_geometry.h and bolt_files.h.
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "core/memory/unified_second_chat.h"
#include "core/plan.h"
#include "core/setup/bolt_files.h"
#include "models/nemotron_h/nemotron_h_moe.h"

namespace tona::install {

// The context of the start the Mac module's anchors were measured at (one agent): `resident_gb` holds its cache
inline constexpr int64_t kMacAnchorCtx = 32768;

// Ornith and Bolt on a Mac: one full cache and a step per further agent, not a full cache each
bool unified_stepped_model(const std::string& model);

// The hyperparameters of the shipped Bolt file as the planners take them
tona::NemotronHparams bolt_hparams(const BoltFile& f);

// The bytes a further conversation holds besides its planes at the context `ctx`: the recurrent state and rollback
// rows, with the DFlash drafter its ring; 0 for a model that is not stepped
int64_t unified_agent_state(const std::string& model, const std::string& drafter, int64_t ctx);

// The engine's start plan for `s.seqs` agents. `resident_gb` is the anchor's working set (metal_resident_gb): the
// weights and every buffer that does not grow with the context, and the cache of kMacAnchorCtx positions, which the
// plan takes off again. Empty for a model that is not stepped
std::optional<tona::backend::UnifiedPlan> unified_second_chat_plan(const Settings& s, double resident_gb,
                                                                   int64_t asked);

// "with N agents: two chats at the same time" or "... take turns" for the plan above; empty for one agent
std::string unified_second_chat_note(const Settings& s, double resident_gb);

}  // namespace tona::install
