// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/ministral_hip.h"

#include <algorithm>

#include "backends/hip/start_terms.h"
#include "core/setup/ministral_geometry.h"
#include "models/ministral3/vram_geometry.h"

namespace tona::install {

int64_t ministral_hip_ctx(const Settings& s, int64_t card, int64_t wanted) {
    const auto reserve = static_cast<int64_t>(engine_reserve_gb(s) * 1e9);
    // the engine plans after its runtime is loaded (the code objects take their memory at the first launch)
    const int64_t usable = card - backend::kHipRuntimeBytes - reserve;
    // the engine's own function for the work buffers of the pass it plans with, with the FP8 prefill
    const int64_t fixed = kMinistralWeightBytes - kMinistralEmbeddingBytes +
                          ministral3::hip_scratch_bytes(kMinistralShape, ministral3::kHipPlanChunk, true);
    const auto row = static_cast<int64_t>(kv_bytes_per_pos("hip", s.model, s.drafter));
    return std::clamp<int64_t>((usable - fixed) / std::max<int64_t>(1, row), 0, wanted);
}

}  // namespace tona::install
