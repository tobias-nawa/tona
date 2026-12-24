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

// The step the setup rounds an automatic context down to when it shows it: the plan counts memory in 2 MiB steps and
// another card's runtime may need about a step more (112 MiB at 14,336 bytes a position), so the shown value stays
// below what the engine gives. An eighth of the smallest offered context, so every offered step is a multiple.
inline constexpr int64_t kContextDisplayStep = kSmallestOfferedCtx / 8;

// What a coding agent has put into the context before the first word of the user: its system prompt and tool
// definitions (docs/contribute/development.md). A normal request runs at about this fill; the speed estimate shows it
// beside the full context.
inline constexpr int64_t kAgentPromptTokens = 20000;

// What "auto" gives where not even the smallest step fits: half of it, 12K of work space beside the instructions
inline constexpr int64_t kContextFloorTokens = kSmallestOfferedCtx / 2;

// The smallest context per agent that a further agent may get
inline constexpr int64_t kAgentContextMinTokens = kSmallestOfferedCtx;

// The decode speed a short chat may lose for more context than the card holds beside everything it could keep there
// (Inkling: experts moved to host RAM; Ornith: cache cells that take expert slots). The total against the base context,
// not once per lever. Decision: 10 %, because a longer context is worth more to a user than the last tenth of speed.
inline constexpr double kContextLossShare = 0.10;

}  // namespace tona
