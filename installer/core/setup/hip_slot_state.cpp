// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/hip_slot_state.h"

#include "backends/hip/kernels/mega_invariants.h"
#include "core/backend_types.h"
#include "core/setup/ornith_geometry.h"
#include "core/setup/q4_rule.h"
#include "models/qwen35moe/slot_state.h"
#include "models/qwen4exp/slot_state.h"

namespace tona::install {

namespace {
constexpr double GB = 1e9;
}  // namespace

double hip_slot_vram_gb(const Settings& s, double fallback) {
    if (s.backend != "hip") return fallback;
    const bool mtp = s.drafter == "mtp";
    if (s.model == "ornith-1.5-35b-a3b")
        return static_cast<double>(tona::qwen35moe::hip_slot_state_bytes(ornith_hparams(), tona::backend::BMAX, mtp)) /
               GB;
    if (const Q4File* f = q4_file_of(s.model))
        return static_cast<double>(tona::qwen4exp::hip_slot_state_bytes(q4_hparams(*f), tona::backend::BMAX,
                                                                        tona::gpu::kMegaRawRing, mtp)) /
               GB;
    return fallback;
}

}  // namespace tona::install
