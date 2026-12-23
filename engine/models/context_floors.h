// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The context sizes that the setup offers and the engine plans for, in one place. Every other floor is a multiple.
#pragma once

#include <array>
#include <cstdint>

namespace tona {

// The smallest context the setup offers: a coding agent's system prompt and tools take about 20,000 tokens
// (docs/contribute/development.md), so 64K leaves room for a task. The offload plans this much KV before it gives
// VRAM to experts.
inline constexpr int64_t kSmallestOfferedCtx = 65536;

// The steps the setup offers besides "auto": the smallest, then doubling up to 256K, the maximum of every model offered
inline constexpr std::array<int64_t, 3> kContextSteps = {kSmallestOfferedCtx, kSmallestOfferedCtx * 2,
                                                         kSmallestOfferedCtx * 4};

// What a coding agent has put into the context before the first word of the user: its system prompt and tool
// definitions (docs/contribute/development.md). A normal request runs at about this fill; the speed estimate shows it
// beside the full context.
inline constexpr int64_t kAgentPromptTokens = 20000;

// What "auto" gives where not even the smallest step fits: half of it, 12K of work space beside the instructions
inline constexpr int64_t kContextFloorTokens = kSmallestOfferedCtx / 2;

// The smallest context per agent that a further agent may get
inline constexpr int64_t kAgentContextMinTokens = kSmallestOfferedCtx;

}  // namespace tona
