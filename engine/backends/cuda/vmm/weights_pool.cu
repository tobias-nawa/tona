// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Ornith slots on pages of the pool: one record per slot, one range per layer (vmm/slot_pool.h, #1638).
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <utility>

#include "backends/cuda/kv_realloc.h"
#include "backends/cuda/weights.h"
#include "base/env.h"
#include "core/memory/kv_dynamic.h"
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

// Pages reserved free at the start for the first step of the cache, and the bytes the pool layers and the plan's hot
// cache were given in total (floor to granules when sizing the pool, so the pool never exceeds the planner's budget)
std::pair<int, size_t> pool_kv_budget(const OffloadPlan& plan, const SeqLayout* kv_layout, size_t granule) {
    const int64_t cells = std::max<int64_t>(0, std::min<int64_t>(plan.max_ctx, plan.kv_hot));
    if (kv_layout == nullptr || kv_layout->n_attn == 0 || cells <= 0) return {0, 0};
    const int64_t first = backend::kv_step_init(cells, kv_step_init_env());
    const int per_layer = kv_layout->kv_v_one() > 0 ? 2 : 1;
    const int n_ranges = static_cast<int>(kv_layout->n_attn) * per_layer;
    const size_t range_cell = (kv_layout->kv_k_one() + kv_layout->kv_v_one()) / static_cast<size_t>(per_layer);
    const size_t first_bytes = static_cast<size_t>(first) * range_cell;
    const int kv_first = n_ranges * static_cast<int>((first_bytes + granule - 1) / granule);
    return {kv_first, static_cast<size_t>(cells) * kv_layout->kv_row()};
}

}  // namespace

bool slot_pool_possible(const Qwen35MoeModel& m, uint32_t layers, size_t& granule, tona::backend::SlotRecord& rec) {
    if (layers == 0 || env::flag("TONA_NO_PAGE_POOL")) return false;
    int device = 0;
    cudaGetDevice(&device);
    granule = CudaPagePool::granule_of(device);
    if (!tona::backend::pages_move(granule != 0, kWindows)) return false;
    rec = record_of(m.layers()[0].moe);
    for (uint32_t l = 1; l < layers; ++l)
        if (record_of(m.layers()[l].moe).stride != rec.stride) return false;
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
    const auto [kv_first, kv_bytes] = pool_kv_budget(plan, kv_layout, granule);
    const size_t planned_bytes =
        static_cast<size_t>(layers) * static_cast<size_t>(plan.slots_per_layer) * m.plan().expert_bytes + kv_bytes;
    const int slot_pages = static_cast<int>(planned_bytes / granule) - kv_first;
    if (slot_pages <= 0) return false;
    SlotPoolShape shape;
    shape.record = rec;
    shape.layers = static_cast<int>(layers);
    shape.max_slots = static_cast<int>(m.hp().n_expert);
    shape.pages = slot_pages;
    shape.kv_pages = kv_first;
    shape.min_slots = static_cast<int>(m.hp().n_expert_used);
    auto pool = std::make_unique<SlotPool>();
    if (!pool->init(device, shape)) return false;
    layer_slots_.assign(m.hp().n_layer, plan.slots_per_layer);
    slot_pool_ = std::move(pool);
    slot_pool_layers_ = layers;
    total_bytes_ += slot_pool_->total_bytes();
    return true;
}

// Slot s of the layer holds the expert the profile seeds (or the expert s): gate, up and down side by side. The records
// of as many slots as the pinned staging buffer holds are built there and copied in one run (the pages of a layer are
// contiguous in its range), so the copies number the bytes over the buffer, as the arenas' runs did.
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
    }
    if (upload_stage_.bytes() < kStageChunkBytes) upload_stage_.alloc(kStageChunkBytes);
    uint8_t* stage = upload_stage_.as<uint8_t>();
    const int per_run = static_cast<int>(std::max<size_t>(1, kStageChunkBytes / rec.stride));
    for (int s0 = 0; s0 < slots; s0 += per_run) {
        const int n = std::min(per_run, slots - s0);
        std::memset(stage, 0, static_cast<size_t>(n) * rec.stride);  // the padding between the parts is zero
        for (int j = 0; j < n; ++j) {
            const int expert = picked.empty() ? s0 + j : picked[static_cast<size_t>(s0 + j)];
            for (size_t i = 0; i < 3; ++i)
                std::memcpy(stage + static_cast<size_t>(j) * rec.stride + rec.offset[i],
                            static_cast<const uint8_t*>(part[i]->data) + static_cast<size_t>(expert) * rec.bytes[i],
                            rec.bytes[i]);
        }
        cuda_check(cudaMemcpy(base + static_cast<size_t>(s0) * rec.stride, stage, static_cast<size_t>(n) * rec.stride,
                              cudaMemcpyHostToDevice),
                   "upload_exps_pool");
    }
}

}  // namespace tona::cuda
