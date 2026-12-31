// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Context and agents of "auto" from the KV row of the model on the backend (engine/core/memory/kv_rows.h, the table the
// backends' tests read) and from where that cache lives: pinned RAM for the Ornith family on HIP, graphics memory next
// to the weights for CUDA, Inkling and Ministral.
#pragma once

#include <string>
#include <vector>

#include "core/plan.h"
#include "models/context_floors.h"
#include "models/inkling/vram_constants.h"

namespace tona::install {

// KV bytes per context position of the model on the backend ("hip", "cuda", "metal"), with the drafter's cache when the
// settings run one that grows with the context. The Coder's row for a model without one.
double kv_bytes_per_pos(const std::string& backend, const std::string& model, const std::string& drafter);

// Conversations the backend runs at once for the model
int kv_max_agents(const std::string& backend, const std::string& model);

// Context per agent to write for the settings (model, RAM, VRAM, agents, drafter). Where the cache is in RAM the
// experts stay pinned first and the context is the largest that fits (plan_context). Where it is in graphics memory the
// engine plans it continuously, so the value is the request that makes the engine give its largest context: its own
// planner is called with the card's numbers (Inkling) or the card's share is divided by the row, never rounded to a
// step.
int plan_kv_context(const std::string& backend, const Settings& s);

// The context the engine's own planner gives for a request of `wanted` positions on the card of the settings (0: it
// does not start). Inkling: the shared planners of the engine with the card's numbers; Ministral: what the weights
// leave.
//
// `row_bytes` replaces the cache row of the table when it is not 0 (a format that the engine does not ship yet).
// `cuda_pass` 0: the pass the engine chooses (1,024 when the card keeps every expert at it, else 512)
// `host_short`: set to the bytes of free RAM that a start with the engine's warning would lack of the reserve. Where
// that is not 0 the setup counts the model as not fitting (0 is returned), the RAM is the reason.
int64_t kv_engine_ctx(const std::string& backend, const Settings& s, int64_t wanted, int64_t row_bytes = 0,
                      int cuda_pass = 0, int64_t* host_short = nullptr);
// The same without the memory of earlier answers (engine_memory.h): what kv_engine_ctx must equal
int64_t kv_engine_ctx_fresh(const std::string& backend, const Settings& s, int64_t wanted, int64_t row_bytes = 0,
                            int cuda_pass = 0, int64_t* host_short = nullptr);

// The context per agent the engine will give for s.ctx on the card (what the setup shows as "about 93K"); s.ctx where
// the card does not limit it
int kv_expected_ctx(const std::string& backend, const Settings& s);

// The context the setup shows for an automatic setting: the engine's value rounded down to kContextDisplayStep (shown
// with "about"). A number the user chose is shown unchanged.
int kv_shown_ctx(const Settings& s, int engine_ctx);

// Smallest context per agent that a further agent may get: a coding agent's instructions and tools take a large part
// of less
inline constexpr int kAgentContextMin = static_cast<int>(kAgentContextMinTokens);

// Graphics memory the engine keeps for the desktop at its start: the function the engine calls
// (startup_vram_reserve_bytes, core/memory/vram_reserve.h) with the card's total memory and the free memory measured
// now, so the larger of its floor and the programs' use plus the margin, capped. The plans count the card's free
// memory less this. Without a total (a Mac, unknown card) it is the floor.
// The Mac's room for a model in GB: the pool (the smaller of vram_gb, the working set, and ram_gb) less what other
// programs hold (vram_used_gb, at least an idle desktop) less a quarter of the policy's floor
// (core/memory/unified_pool.h)
double unified_room_gb(const Settings& s);
double engine_reserve_gb(const Settings& s);

// The settings as they would be on the idle card: the memory the card has in total, no other program on it (a limit
// the user chose stays). Lasting choices (model, drafter, number of agents) follow from this, never from the memory
// that happens to be free while the setup runs; only the context shown may use the present state.
Settings idle_card(const Settings& s);

// RAM limit the setup writes for a machine with `total_gb` GB of RAM: what the engine's own rule leaves
// (effective_ram_reserve_gb: its policy reserve, at most a fifth of the RAM, at least 2 GB), at least 8 GB
double engine_ram_limit_gb(double total_gb, const std::string& priority = "balanced");

// One plain sentence when the programs open now hold at least twice the engine's floor of graphics memory; empty
// otherwise. Closing them gives more context.
std::string desktop_use_note(const Settings& s);

// Below this context per agent the engine keeps too little for a conversation, or does not start: the model is not
// offered on the card. Between it and kContextFloor the model stays, for chat and documents.
inline constexpr int kContextUseful = 8192;

// The context per agent one agent of `model` (with `drafter`) gets on a card of `card_gb` GiB with `ram_gb` GiB RAM as
// the setup configures it (the card's memory less 1 GB, the RAM limit of engine_ram_limit_gb): the setup's choice of
// models asks it
int kv_card_context(const std::string& model, const std::string& drafter, double card_gb, double ram_gb,
                    const std::string& backend = "hip");

// The context one agent gets on a Mac with `working_set_gib` GiB of GPU working set and `ram_gib` GiB of RAM, planned
// as the Metal backend starts: the weights, the cache and every buffer share one pool, and the engine's own planner
// (kv_engine_ctx) gives 0 where it does not start. Models whose cache the engine does not plan (Coder, Ornith, Qwen4,
// Bolt, Bienenelfe) take the pool less the weights they keep resident (metal_resident_gb) over the bytes of one
// position of their cache, in grains of kContextGrain, with no floor; a model without a cache row (audio, documents)
// returns kContextFloor. The setup's choice of models asks it; the card-based kv_card_context assumed a discrete card.
//
// `resident_gb`: the weights the model keeps resident on a Mac (the Apple module's anchors, metal_resident_gb in
// core/module.h); the arithmetic is here so the engine's plan test links it without the module.
int kv_unified_context(const std::string& model, const std::string& drafter, double working_set_gib, double ram_gib,
                       double resident_gb);
// The same for settings that carry the pool (vram_gb: working set, ram_gb: RAM limit, in GB)
int kv_unified_context(const Settings& s, double resident_gb);

// The context the recommended setup `s` gets when the engine starts, on any platform: the engine's planner for the
// models that plan it, the card's share divided by the row for the others, on a Mac the unified planner. 0: the engine
// refuses to start. The gate of the recommendation reads it. (ranking.cpp: it needs the Mac module's resident weights)
int64_t kv_start_context(const std::string& backend, const Settings& s);

// RAM limit from which the setup asks for two agents. Below the RAM that keeps all experts pinned, the cache does not
// limit the context; the floor then is the positions the setup hands out in total (kContextFloor per wanted agent)
inline constexpr double kTwoAgentRamGb = 24;

// The most agents up to `wanted`. The first takes what the card holds; each further one only while all keep at least
// kAgentContextMin; at least one
int fit_agents(const std::string& backend, const Settings& s, int wanted);

// What another agent would cost in context, so the user can decide (the report shows the context the engine gives)
std::vector<Note> kv_context_notes(const std::string& backend, const Settings& s);

}  // namespace tona::install
