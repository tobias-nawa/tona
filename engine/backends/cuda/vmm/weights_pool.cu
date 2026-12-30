// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Ornith slots on pages of the pool: one record per slot, one range per layer (vmm/slot_pool.h, #1638).
#include <vector>

#include "backends/cuda/kv_realloc.h"
#include "backends/cuda/vmm/pool_helpers.h"
#include "backends/cuda/weights.h"

namespace tona::cuda {

bool slot_pool_possible(const Qwen35MoeModel& m, uint32_t layers, size_t& granule, tona::backend::SlotRecord& rec) {
    if (layers == 0) return false;
    granule = slot_pool_granule();
    if (granule == 0) return false;
    rec = slot_record_gud(m.layers()[0].moe);
    for (uint32_t l = 1; l < layers; ++l)
        if (slot_record_gud(m.layers()[l].moe).stride != rec.stride) return false;
    return true;
}

// The pages the slots take at the start: the planned bytes of the pool layers' slots plus the plan's hot cache, less
// the pages reserved free for the first step of the cache. The layers share them by page_split.h. A model whose layers
// differ in quant type keeps today's arenas: one record size serves all layers.
bool Weights::start_slot_pool(const Qwen35MoeModel& m, const OffloadPlan& plan, uint32_t layers,
                              const SeqLayout* kv_layout) {
    size_t granule = 0;
    tona::backend::SlotRecord rec;
    if (resident_ || plan.slots_per_layer <= 0 || !slot_pool_possible(m, layers, granule, rec)) return false;
    int device = 0;
    cudaGetDevice(&device);
    const std::vector<size_t> k_cells =
        kv_layout ? std::vector<size_t>(kv_layout->n_attn, kv_layout->kv_k_one()) : std::vector<size_t>{};
    const std::vector<size_t> v_cells =
        kv_layout ? std::vector<size_t>(kv_layout->n_attn, kv_layout->kv_v_one()) : std::vector<size_t>{};
    const PoolKvBudget kv =
        pool_kv_budget_layers(k_cells, v_cells, plan.max_ctx, plan.kv_hot, kv_step_init_env(), granule);
    const size_t planned_bytes =
        static_cast<size_t>(layers) * static_cast<size_t>(plan.slots_per_layer) * m.plan().expert_bytes + kv.kv_bytes;
    const int slot_pages = pool_slot_pages(planned_bytes, granule, kv, "CUDA weights");
    if (slot_pages <= 0) {
        if (kv_layout != nullptr)
            std::fprintf(stderr,
                         "CUDA weights: VMM slot pool failed to start for %u layers (no slot pages); falling back to "
                         "fixed arenas\n",
                         layers);
        return false;
    }
    SlotPoolShape shape;
    shape.record = rec;
    shape.layers = static_cast<int>(layers);
    shape.max_slots = static_cast<int>(m.hp().n_expert);
    shape.pages = slot_pages;
    shape.kv_pages = kv.kv_first_pages;
    shape.min_slots = static_cast<int>(m.hp().n_expert_used);
    auto pool = std::make_unique<SlotPool>();
    if (!pool->init(device, shape)) {
        if (kv_layout != nullptr)
            std::fprintf(stderr,
                         "CUDA weights: VMM slot pool init failed for %u layers (%d pages, granule %zu); falling back "
                         "to fixed arenas\n",
                         layers, slot_pages, granule);
        return false;
    }
    layer_slots_.assign(m.hp().n_layer, plan.slots_per_layer);
    slot_pool_ = std::move(pool);
    slot_pool_layers_ = layers;
    total_bytes_ += slot_pool_->total_bytes();
    return true;
}

// Slot s of the layer holds the expert the profile seeds (or the expert s): gate, up and down side by side.
void Weights::upload_exps_pool(const MoeWeights& src, DevMoe& dst, size_t layer) {
    const int slots = slots_of(layer);
    const TensorInfo* parts[3] = {src.gate_exps, src.up_exps, src.down_exps};
    DevMat* out[3] = {&dst.gate_exps, &dst.up_exps, &dst.down_exps};
    const RecordUpload u{slot_pool_->base(layer), slot_record_gud(src), 3, slots, &upload_stage_, kStageChunkBytes};
    upload_exps_record(u, parts, out, seed_.slot_experts(layer, slots));
}

}  // namespace tona::cuda
