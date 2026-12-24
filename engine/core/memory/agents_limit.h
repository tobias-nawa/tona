// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The number of conversations an engine offers: TONA_SEQS is the user's upper limit, and without it the engine offers
// what the model runs on this backend (core/memory/kv_rows.h max_agents). A chat that does not exist holds nothing, so
// the maximum costs no memory until a second chat starts. One function reads the variable for every backend.
#pragma once

#include <algorithm>

#include "base/env.h"

namespace tona::backend {

// `model_max`: the conversations the model runs here; `smax`: the slots the backend's tables hold
inline int agents_from_env(int model_max, int smax) {
    const int cap = std::clamp(model_max, 1, std::max(1, smax));
    if (!env::text("TONA_SEQS")) return cap;
    return static_cast<int>(std::clamp<int64_t>(env::integer("TONA_SEQS", cap), 1, cap));
}

}  // namespace tona::backend
