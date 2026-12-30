// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Bolt (nemotron_h_moe) expert slots on pages of the pool: uneven MoE layers, one record per slot, one range per
// MoE layer (vmm/slot_pool.h).
#include <algorithm>
#include <limits>
#include <vector>

#include "backends/cuda/kv_realloc.h"
#include "backends/cuda/models/nemotron_h/nh_weights.h"
#include "backends/cuda/vmm/pool_helpers.h"

namespace tona::cuda {
namespace {

// Match nh_align256 in nh_plan.h, nh_backend.cu, nh_cache.h, and nh_weights.cu so pool strides equal planned sizes
constexpr size_t kNhRecordAlign = 256;

size_t pages_for(size_t bytes, size_t granule) { return (bytes + granule - 1) / granule; }

// Distribute `total_pages` across uneven MoE layers starting from each layer's floored planned bytes, respecting
// [least, max]. Returns empty when the pages cannot hold every layer's minimum.
std::vector<LayerSlotSpec> nh_distribute_pages(const std::vector<LayerSlotSpec>& base,
                                               const std::vector<int>& planned_slots, int total_pages, size_t granule) {
    std::vector<LayerSlotSpec> out = base;
    std::vector<int> least(base.size(), 0);
    std::vector<int> cap(base.size(), 0);
    int sum = 0;
    int min_sum = 0;
    for (size_t i = 0; i < base.size(); ++i) {
        least[i] =
            static_cast<int>(pages_for(static_cast<size_t>(std::max(0, base[i].min_slots)) * base[i].stride, granule));
        cap[i] = static_cast<int>(pages_for(static_cast<size_t>(base[i].max_slots) * base[i].stride, granule));
        const int want =
            static_cast<int>((static_cast<size_t>(std::max(0, planned_slots[i])) * base[i].stride) / granule);
        out[i].pages = std::clamp(want, least[i], cap[i]);
        sum += out[i].pages;
        min_sum += least[i];
    }
    if (min_sum > total_pages) return {};
    while (sum > total_pages) {
        size_t best = 0;
        int spare = -1;
        for (size_t i = 0; i < out.size(); ++i) {
            const int s = out[i].pages - least[i];
            if (s > spare) spare = s, best = i;
        }
        if (spare <= 0) return {};
        --out[best].pages, --sum;
    }
    while (sum < total_pages) {
        size_t best = out.size();
        int best_deficit = std::numeric_limits<int>::min();
        for (size_t i = 0; i < out.size(); ++i) {
            if (out[i].pages >= cap[i]) continue;
            const int cur = static_cast<int>((static_cast<size_t>(out[i].pages) * granule) / out[i].stride);
            const int def = planned_slots[i] - cur;
            if (def > best_deficit) best_deficit = def, best = i;
        }
        if (best == out.size()) break;
        ++out[best].pages, ++sum;
    }
    return out;
}

}  // namespace

bool nh_slot_pool_possible(const NemotronHMoeModel& m, size_t& granule) {
    if (m.moe_shape().n_layer == 0) return false;
    granule = slot_pool_granule();
    return granule != 0;
}

bool NhWeights::start_slot_pool(const NemotronHMoeModel& m, uint32_t pool_moe_layers, const NhSeqLayout* kv_layout) {
    const size_t granule = slot_pool_granule();
    if (resident_or_empty(pool_moe_layers) || granule == 0 || kv_layout == nullptr) return false;
    int device = 0;
    cudaGetDevice(&device);
    const PoolKvBudget kv = pool_kv_budget_layers(kv_layout->kv_k_cell, kv_layout->kv_v_cell, plan_.base.max_ctx,
                                                  plan_.base.kv_hot, kv_step_init_env(), granule);
    std::vector<LayerSlotSpec> base;
    std::vector<int> planned;
    size_t planned_exp_bytes = 0;
    for (uint32_t i = 0; i < pool_moe_layers; ++i) {
        const NhMoeLayerPlan& mp = plan_.moe[i];
        const tona::backend::SlotRecord rec = slot_record_ud(m.layers()[mp.block].moe, kNhRecordAlign);
        if (rec.stride == 0) return false;
        base.push_back({rec.stride, static_cast<int>(mp.n_expert), static_cast<int>(mp.n_used), 0});
        planned.push_back(mp.slots);
        planned_exp_bytes += static_cast<size_t>(mp.slots) * mp.one_exp_bytes;
    }
    const int slot_pages = pool_slot_pages(planned_exp_bytes + kv.kv_bytes, granule, kv, "CUDA nemotron_h_moe");
    if (slot_pages <= 0) {
        std::fprintf(stderr,
                     "CUDA nemotron_h_moe: VMM slot pool failed to start for %u layers (no slot pages); falling back "
                     "to fixed arenas\n",
                     pool_moe_layers);
        return false;
    }
    const std::vector<LayerSlotSpec> specs = nh_distribute_pages(base, planned, slot_pages, granule);
    if (specs.empty()) {
        std::fprintf(stderr,
                     "CUDA nemotron_h_moe: VMM slot pool cannot fit minimum slots for %u layers (%d pages); falling "
                     "back to fixed arenas\n",
                     pool_moe_layers, slot_pages);
        return false;
    }
    auto pool = std::make_unique<SlotPool>();
    if (!pool->init_uneven(device, kv.kv_first_pages, specs)) {
        std::fprintf(stderr,
                     "CUDA nemotron_h_moe: VMM slot pool init failed for %u layers (%d pages, granule %zu); falling "
                     "back to fixed arenas\n",
                     pool_moe_layers, slot_pages, granule);
        return false;
    }
    slot_pool_ = std::move(pool);
    slot_pool_layers_ = pool_moe_layers;
    return true;
}

void NhWeights::upload_moe_pool(const NemotronLayer& src, size_t moe_idx, NhDevMoe& dst) {
    const int slots = slots_of(moe_idx);
    const TensorInfo* parts[2] = {src.moe.up_exps, src.moe.down_exps};
    DevMat* out[2] = {&dst.up_exps, &dst.down_exps};
    const RecordUpload u{slot_pool_->base(moe_idx), slot_record_ud(src.moe, kNhRecordAlign), 2, slots, &stage_buf_,
                         kStageChunkBytes};
    upload_exps_record(u, parts, out, seed_.slot_experts(moe_idx, slots));
}

}  // namespace tona::cuda
