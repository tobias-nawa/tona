// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How many KV cells the plans of every backend count for n conversations. One conversation is planned at the full
// context. Each further one counts its first KV step (the size it starts with, core/memory/kv_dynamic.h) and its own
// recurrent state, and grows later out of what is free; when nothing is free it takes turns with the others (the park
// path). A lone conversation therefore gets all the context and expert slots the card holds, and a second one never
// costs the first any of them.
#pragma once

#include <algorithm>
#include <cstdint>

#include "core/memory/kv_dynamic.h"

namespace tona::backend {

// Cells the plan reserves for n conversations of at most `cells` cells each.
inline int64_t counted_cells(int n_seq, int64_t cells) {
    const int64_t extra = std::max(0, n_seq - 1);
    return cells + extra * kv_step_init(cells);
}

// What of the further conversations' bytes the plan reserves: all of them when they fit next to the first
// conversation, as many as fit otherwise, never so many that the first one would not start. A conversation without
// reserved room takes turns instead of failing (the park path).
inline size_t reserved_extra(size_t first_fixed, size_t extra, size_t usable) {
    return first_fixed >= usable ? 0 : std::min(extra, usable - first_fixed);
}

}  // namespace tona::backend
