// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The switch of the staged row read of host experts (kernels/matvec_exp_host.h), read by the kernels that run it and by
// the decode price of the plan (models/inkling2/ik_ring_budget.h), so the price and the path cannot differ.
#pragma once

#include "base/env.h"

namespace tona::cuda {

// On unless TONA_CUDA_HOST_ROWS=0 (research/measurements/2026-12-23-cuda-host-rows.md)
inline constexpr bool kHostRowsDefault = true;

inline bool host_rows_enabled() {
    static const bool on = env::integer("TONA_CUDA_HOST_ROWS", kHostRowsDefault ? 1 : 0) != 0;
    return on;
}

}  // namespace tona::cuda
