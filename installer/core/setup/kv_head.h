// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The head of the cache that the engine keeps in graphics memory, planned with the engine's own functions.
#pragma once

#include <cstdint>
#include <string>

#include "core/plan.h"

namespace tona::install {

// Cells of every cache layer that stay in graphics memory for the first agent, for models whose engine splits the
// cache by position (core/memory/kv_place.h KvSplit); 0 for a cache that sits whole in RAM (no head) or whole in VRAM.
// The cells above the head are what the RAM limit has to hold. Uses KvSplit::default_budget with
// kOrnithFamilyKvPolicy, keep_expert_minimum and KvSplit::plan, so a changed policy reaches the setup by itself.
int64_t kv_hot_cells(const std::string& platform, const Settings& s, int agents);

}  // namespace tona::install
