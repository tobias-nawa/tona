// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/other_engine.h"

#include <algorithm>

#include "backends/metal/host_math.h"
#include "core/model_memory.h"
#include "core/setup/kv_plan.h"
#include "core/setup/ministral_cuda.h"
#include "core/setup/ministral_geometry.h"
#include "core/setup/ministral_hip.h"
#include "models/ministral3/vram_geometry.h"

namespace tona::install {

namespace {

constexpr double GB = 1e9;

// Ministral on the Mac: the largest context whose start (models/ministral3/vram_geometry.h) holds the room
int64_t ministral_metal_ctx(const Settings& s, int64_t pool, int64_t wanted) {
    const int chunk = tona::metal::metal_prefill_chunk(static_cast<uint64_t>(s.vram_gb * GB));
    const auto row = static_cast<int64_t>(kv_bytes_per_pos("metal", s.model, s.drafter));
    const ministral3::MetalLoad load{kMinistralShape, kMinistralWeightBytes, chunk, row, std::max(1, s.seqs), true};
    return ministral3::metal_planned_ctx(load, pool, 0, wanted, 1);  // the margin is in the room
}

}  // namespace

// Ministral: the Mac, CUDA and HIP formulas, elsewhere what the weights and the reserve leave
int64_t other_engine_ctx(const std::string& backend, const Settings& s, int64_t card, int64_t wanted) {
    if (backend == "metal" && s.model == "ministral-3-14b") return ministral_metal_ctx(s, card, wanted);
    if (backend == "cuda" && s.model == "ministral-3-14b") return ministral_cuda_ctx(s, card, wanted);
    if (backend == "hip" && s.model == "ministral-3-14b") return ministral_hip_ctx(s, card, wanted);
    const ModelMemoryProfile& mem = model_memory_of(s);
    return std::min<int64_t>(
        wanted, std::max<int64_t>(0, (card - static_cast<int64_t>((mem.vram_base_gb + engine_reserve_gb(s)) * GB)) /
                                         static_cast<int64_t>(kv_bytes_per_pos(backend, s.model, s.drafter))));
}

}  // namespace tona::install
