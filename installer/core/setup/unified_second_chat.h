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

// What a start of the shipped file measured before the cache (research/measurements/2026-12-24-mac-auto-context.md):
// `taken` the bytes the mapped weights and the allocations hold, `fixed` the bytes of a trial build that do not grow
// with the context. They are the terms the engine's start fits the context with; nullptr for a model that is not
// stepped
struct MacStartTerms {
    const char* model;
    int64_t taken, fixed;
};
const MacStartTerms* mac_start_terms(const std::string& model);

// The engine's start plan for `seqs` agents in `usable` bytes (core/memory/unified_pool.h, the pool less what other
// programs hold and the margin), with the start's own terms; empty for a model that is not stepped, a plan with no
// context where not even one grain fits
std::optional<tona::backend::UnifiedPlan> unified_plan_at(const std::string& model, const std::string& drafter,
                                                          int seqs, int64_t usable, int64_t asked);

// The same for the settings: `usable` is the room of this Mac now, what other programs hold included when the setup
// reads it (Settings::vram_used_gb), else the bound of an idle desktop (unified_room_gb)
std::optional<tona::backend::UnifiedPlan> unified_second_chat_plan(const Settings& s, int64_t asked);

// "with N agents: two chats at the same time" or "... take turns" for the plan above; empty for one agent
std::string unified_second_chat_note(const Settings& s);

}  // namespace tona::install
