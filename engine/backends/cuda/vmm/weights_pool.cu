// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Ornith slots on pages of the pool: one record per slot, one range per layer (vmm/slot_pool.h, #1638).
#include <cstdio>

#include "backends/cuda/weights.h"
#include "base/env.h"
#include "core/memory/pool_support.h"
#include "core/memory/slot_record.h"
#include "gguf/gguf.h"

namespace tona::cuda {
namespace {

// 16-byte vector loads of the dense kernels (kernels/matvec_dense_fast.h) read a record at a multiple of 16
constexpr size_t kRecordAlign = 16;

constexpr bool kWindows =
#ifdef _WIN32
    true;
#else
    false;
#endif

tona::backend::SlotRecord record_of(const MoeWeights& m) {
    return tona::backend::make_slot_record(bytes_per_expert(m.gate_exps), bytes_per_expert(m.up_exps),
                                           bytes_per_expert(m.down_exps), kRecordAlign);
}

}  // namespace

// The pages that the planner's slots would take (every layer's planned count of records), shared by the layers by
// page_split.h. A model whose layers differ in quant type keeps today's arenas: one record size serves all layers.
bool Weights::start_slot_pool(const Qwen35MoeModel& m, const OffloadPlan& plan, uint32_t layers) {
    if (resident_ || layers == 0 || plan.slots_per_layer <= 0 || env::flag("TONA_NO_PAGE_POOL")) return false;
    int device = 0;
    cudaGetDevice(&device);
    const size_t granule = CudaPagePool::granule_of(device);
    if (!tona::backend::pages_move(granule != 0, kWindows)) return false;
    const tona::backend::SlotRecord rec = record_of(m.layers()[0].moe);
    for (uint32_t l = 1; l < layers; ++l)
        if (record_of(m.layers()[l].moe).stride != rec.stride) return false;
    SlotPoolShape shape;
    shape.record = rec;
    shape.layers = static_cast<int>(layers);
    shape.max_slots = static_cast<int>(m.hp().n_expert);
    shape.pages = static_cast<int>(static_cast<size_t>(layers) * static_cast<size_t>(plan.slots_per_layer) *
                                   rec.stride / granule);
    shape.min_slots = static_cast<int>(m.hp().n_expert_used);
    auto pool = std::make_unique<SlotPool>();
    if (!pool->init(device, shape)) return false;
    layer_slots_.assign(m.hp().n_layer, plan.slots_per_layer);
    for (uint32_t l = 0; l < layers; ++l) layer_slots_[l] = pool->slots(l);
    slot_pool_ = std::move(pool);
    slot_pool_layers_ = layers;
    return true;
}

// Slot s of the layer holds the expert the profile seeds (or the expert s): gate, up and down side by side
void Weights::upload_exps_pool(const MoeWeights& src, DevMoe& dst, size_t layer) {
    const tona::backend::SlotRecord rec = record_of(src);
    uint8_t* base = slot_pool_->base(layer);
    const int slots = slots_of(layer);
    const std::vector<int> picked = seed_.slot_experts(layer, slots);
    const TensorInfo* part[3] = {src.gate_exps, src.up_exps, src.down_exps};
    DevMat* out[3] = {&dst.gate_exps, &dst.up_exps, &dst.down_exps};
    for (size_t i = 0; i < 3; ++i) {
        DevMat& dm = *out[i];
        dm.type = part[i]->type;
        dm.k = static_cast<int64_t>(part[i]->dims[0]);
        dm.out_rows = static_cast<int64_t>(part[i]->dims[1]);
        dm.row_bytes = type_row_bytes(part[i]->type, dm.k);
        dm.exp_bytes = static_cast<int64_t>(rec.stride);  // the stride between two experts of this matrix
        dm.ext_ptr = base + rec.offset[i];
        for (int s = 0; s < slots; ++s) {
            const int expert = picked.empty() ? s : picked[static_cast<size_t>(s)];
            cuda_memcpy_h2d(dm.ext_ptr + static_cast<size_t>(s) * rec.stride,
                            static_cast<const uint8_t*>(part[i]->data) + static_cast<size_t>(expert) * rec.bytes[i],
                            rec.bytes[i], upload_stage_, "upload_exps_pool");
        }
    }
}

}  // namespace tona::cuda
