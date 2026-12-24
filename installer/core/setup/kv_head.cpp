// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/kv_head.h"

#include <algorithm>
#include <cstddef>

#include "core/memory/kv_place.h"
#include "core/memory/kv_rows.h"
#include "core/model_memory.h"
#include "core/setup/kv_plan.h"

namespace tona::install {

namespace {

constexpr double GB = 1e9;
constexpr int64_t kTopCells = 262144;  // the largest request: the head is the same for a smaller one (min with it)

}  // namespace

int64_t kv_hot_cells(const std::string& platform, const Settings& s, int agents) {
    const kvrows::Model& m = kvrows::model_of(s.model);
    const kvrows::BackendRow& r = kvrows::row_for(m, platform == "cuda" ? kvrows::Backend::Cuda : kvrows::Backend::Hip);
    if (!r.hot_head || m.layout.layers <= 0) return 0;
    const ModelMemoryProfile& mem = model_memory_of(s);
    // The engine plans the head after its work buffers and before the dense weights (hip/runtime/mega_alloc.cpp
    // plan_kv_split from setup_kv in alloc_buffers). The setup has no size function for those buffers, so it takes the
    // safe side: all of the profile's dense weights, scratch and workspace are already allocated, which gives the
    // engine a larger free memory than this and so a head at least as long.
    const auto free_bytes = static_cast<int64_t>(std::max(0.0, s.vram_gb - mem.vram_base_gb) * GB);
    const auto reserve = static_cast<int64_t>(engine_reserve_gb(s) * GB);
    const auto min_slot = static_cast<size_t>(mem.min_slots * mem.vram_slot_gb * GB);
    const bool drafting = !(s.drafter == "none" || s.drafter.empty());
    // HIP plans the head once, for the first agent's buffers (further conversations are allocated later and grow in
    // pinned RAM), so the other agents count in RAM whole. CUDA plans n_main * seqs buffers: the head divides by
    // agents.
    const auto copies = static_cast<size_t>(platform == "cuda" ? std::max(1, agents) : 1);
    const int64_t layer_row = r.pos_bytes / m.layout.layers;
    const auto mtp_row = static_cast<size_t>(drafting ? r.drafter_vram_bytes : 0);
    const backend::KvLayout lay{static_cast<size_t>(m.layout.layers) * copies, mtp_row > 0 ? copies : size_t{0},
                                kTopCells, static_cast<size_t>(layer_row), mtp_row};
    const size_t budget = backend::KvSplit::keep_expert_minimum(
        backend::KvSplit::default_budget(lay, free_bytes, reserve, backend::kOrnithFamilyKvPolicy), free_bytes, reserve,
        min_slot);
    const backend::KvSplit split = backend::KvSplit::plan(lay, budget);
    // CUDA keeps the MTP buffers in VRAM (cuda/kv_plan.h): a budget below them leaves no head there
    return platform == "cuda" && split.mtp_host ? 0 : split.hot;
}

}  // namespace tona::install
