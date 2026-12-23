// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling's KV rows on Metal grow in steps (core/memory/kv_dynamic.h) instead of holding max_ctx rows from the load:
// the global visits' rows of every slot and the DSpark drafter's full-attention layer.
#pragma once
#include <cstdint>

namespace tona::metal::ink {

// The first step (TONA_KV_STEP_INIT, 0: max_ctx from the load)
int64_t kv_first_step(int64_t max_ctx);

}  // namespace tona::metal::ink
