// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Parallel agents and context per agent: "auto" keeps the RAM for the experts to stay pinned and gives every agent the
// largest context that fits in what is left.
#pragma once

#include <string>
#include <vector>

#include "core/plan.h"
#include "models/context_floors.h"

namespace tona::install {

class Module;
struct Limits;
struct Settings;

// Lowest context "auto" gives: a coding agent's system prompt and tool definitions take about 20,000 tokens
// (docs/contribute/development.md), so 32K leaves 12K to work in; a smaller context cannot hold a task
constexpr int kContextFloor = static_cast<int>(kContextFloorTokens);
constexpr int kMaxAgents = 4;

// What the user can pick besides "auto", smallest first; 256K is the maximum of every model Tona offers. "auto"
// gives the floor where not even the first step fits.
const std::vector<int>& context_steps();

// What the number of the context means: it is fitted again at every start of the engine
inline constexpr const char* kContextNowText =
    "This is the context with the programs that are open now; the engine fits it again at every start.";

// Initial stepped RAM KV size for lazy cold slots (Stage 2b, #32: 16K -> 32K -> ... -> max_ctx)
constexpr int kDynamicKvInit = 16384;

// The grain of a planned context: a whole K, as the setup shows it
constexpr int kContextGrain = 1024;

struct ContextBudget {
    double ram_gb = 0;            // RAM limit of the engine
    double pin_gb = 0;            // RAM at which all experts stay pinned (the KV cache comes on top)
    double kv_bytes_per_pos = 0;  // KV cache of one agent per context position
    int agents = 1;
    bool dynamic_kv = false;  // true: lazy/stepped cold slots start at min(ctx, kDynamicKvInit)
    // Cells of every cache layer that the engine keeps in graphics memory for the first agent (the head of KvSplit):
    // the RAM holds only the positions above it. 0: the whole cache is pinned.
    int hot_cells = 0;
};

// RAM bytes required for KV under static (all agents at full ctx) or dynamic stepped allocation (slot 0 full,
// additional agents start at kDynamicKvInit and grow on demand)
double kv_budget_bytes(const ContextBudget& b, int ctx);

// The largest context, in grains of kContextGrain and at most the top step, whose KV cache for all agents fits in the
// RAM above `pin_gb`, never below kContextFloor
int plan_context(const ContextBudget& b);

// "256K" for 262144 (1K = 1024 tokens)
std::string context_text(int ctx);
// "256K" or "256k" to tokens; 0 if the text is not a size
int parse_context(const std::string& text);

// Cuts agents and context to what the backend offers (Module::limits): at most max_agents, no "auto" where there is no
// plan, a context from the backend's sizes (the largest not above the setting, else the smallest)
void apply_limits(const Module* m, Settings& s);

// limits_for(model) of the module, with the agents cut again to what the engine runs under the drafter the settings
// name (Inkling on Metal: one conversation with DSpark); the pages offer exactly this
Limits limits_of(const Module& m, const Settings& s);

// Sets s.ctx from the backend's plan when s.ctx_auto; a fixed size stays. No module (no supported GPU): unchanged.
void resolve_context(const Module* m, Settings& s);

}  // namespace tona::install
