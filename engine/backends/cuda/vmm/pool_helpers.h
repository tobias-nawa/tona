// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared helpers for models that place expert slots and KV caches on moving VMM pages (vmm/slot_pool.h, vmm/kv_pages.h,
// #1638): record builders, staged record upload, first-step KV page budget, and KV range binding templates.
#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/vmm/kv_pages.h"
#include "backends/cuda/vmm/page_pool.h"
#include "backends/cuda/vmm/pool_support.h"
#include "backends/cuda/weights.h"
#include "base/env.h"
#include "core/memory/kv_dynamic.h"
#include "core/memory/page_take.h"
#include "core/memory/slot_record.h"
#include "gguf/gguf.h"

namespace tona::cuda {

inline constexpr bool kVmmWindows =
#ifdef _WIN32
    true;
#else
    false;
#endif

// Card granule when moving pages are enabled and supported, else 0.
inline size_t slot_pool_granule() {
    if (env::flag("TONA_NO_PAGE_POOL")) return 0;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return 0;
    const size_t granule = CudaPagePool::granule_of(device);
    return tona::backend::pages_move(granule != 0, kVmmWindows) ? granule : 0;
}

inline bool same_slot_record(const tona::backend::SlotRecord& a, const tona::backend::SlotRecord& b) {
    return a.stride == b.stride && a.offset == b.offset && a.bytes == b.bytes;
}

inline tona::backend::SlotRecord slot_record_gud(const MoeWeights& m) {
    return tona::backend::make_slot_record(bytes_per_expert(m.gate_exps), bytes_per_expert(m.up_exps),
                                           bytes_per_expert(m.down_exps), tona::backend::kSlotRecordAlign);
}

inline tona::backend::SlotRecord slot_record_ud(const MoeWeights& m, size_t align = tona::backend::kSlotRecordAlign) {
    return tona::backend::make_slot_record(bytes_per_expert(m.up_exps), bytes_per_expert(m.down_exps), 0, align);
}

struct PoolKvBudget {
    int kv_first_pages = 0;  // pages reserved free at start for the first KV step
    size_t kv_bytes = 0;     // unrounded bytes of the planned hot KV cache
};

inline PoolKvBudget pool_kv_budget_layers(const std::vector<size_t>& k_cells, const std::vector<size_t>& v_cells,
                                          int64_t max_ctx, int64_t kv_hot, int64_t step_init_env, size_t granule) {
    const int64_t cells = std::max<int64_t>(0, std::min<int64_t>(max_ctx, kv_hot));
    if (k_cells.empty() || cells <= 0 || granule == 0) return {};
    const int64_t first = backend::kv_step_init(cells, step_init_env);
    PoolKvBudget b;
    for (size_t i = 0; i < k_cells.size(); ++i) {
        const size_t k_one = k_cells[i];
        const size_t v_one = i < v_cells.size() ? v_cells[i] : 0;
        if (k_one > 0)
            b.kv_first_pages += static_cast<int>((static_cast<size_t>(first) * k_one + granule - 1) / granule);
        if (v_one > 0)
            b.kv_first_pages += static_cast<int>((static_cast<size_t>(first) * v_one + granule - 1) / granule);
        b.kv_bytes += static_cast<size_t>(cells) * (k_one + v_one);
    }
    return b;
}

// Pages left for expert slots after reserving kv_first_pages free inside the planner's byte budget.
// Keeps total_pages <= planned_bytes / granule and logs when per-range KV rounding takes bytes from slots.
inline int pool_slot_pages(size_t planned_bytes, size_t granule, const PoolKvBudget& kv, const char* tag) {
    if (granule == 0) return 0;
    const size_t total_pages = planned_bytes / granule;
    const size_t first_pages = static_cast<size_t>(std::max(0, kv.kv_first_pages));
    if (total_pages <= first_pages) {
        std::fprintf(stderr, "%s: VMM pool budget (%zu pages) cannot cover %zu initial KV pages\n", tag, total_pages,
                     first_pages);
        return 0;
    }
    const size_t first_bytes = first_pages * granule;
    if (first_bytes > kv.kv_bytes) {
        std::fprintf(stderr, "%s: initial KV page rounding uses %zu bytes beyond %zu planned KV bytes\n", tag,
                     first_bytes - kv.kv_bytes, kv.kv_bytes);
    }
    const size_t slot_pages = total_pages - first_pages;
    if (slot_pages > static_cast<size_t>(INT_MAX)) return 0;
    return static_cast<int>(slot_pages);
}

struct RecordUpload {
    uint8_t* base = nullptr;
    tona::backend::SlotRecord rec;
    int n_parts = 0;
    int slots = 0;
    PinnedBuf* stage = nullptr;
    size_t stage_bytes = kStageChunkBytes;
};

// Build packed slot records in the pinned staging buffer and copy them in runs into the layer's contiguous VA range.
inline void upload_exps_record(const RecordUpload& u, const TensorInfo* const* parts, DevMat* const* out,
                               const std::vector<int>& picked) {
    const tona::backend::SlotRecord& rec = u.rec;
    for (int i = 0; i < u.n_parts; ++i) {
        DevMat& dm = *out[i];
        dm.type = parts[i]->type;
        dm.k = static_cast<int64_t>(parts[i]->dims[0]);
        dm.out_rows = static_cast<int64_t>(parts[i]->dims[1]);
        dm.row_bytes = type_row_bytes(parts[i]->type, dm.k);
        dm.exp_bytes = static_cast<int64_t>(rec.stride);
        dm.ext_ptr = u.base + rec.offset[i];
    }
    if (u.slots <= 0 || rec.stride == 0) return;
    const size_t buf_bytes = std::max(u.stage_bytes, rec.stride);
    if (u.stage->bytes() < buf_bytes) u.stage->alloc(buf_bytes);
    uint8_t* stage = u.stage->as<uint8_t>();
    const int per_run = static_cast<int>(std::max<size_t>(1, buf_bytes / rec.stride));
    for (int s0 = 0; s0 < u.slots; s0 += per_run) {
        const int n = std::min(per_run, u.slots - s0);
        std::memset(stage, 0, static_cast<size_t>(n) * rec.stride);
        for (int j = 0; j < n; ++j) {
            const int expert = picked.empty() ? s0 + j : picked[static_cast<size_t>(s0 + j)];
            for (int i = 0; i < u.n_parts; ++i)
                std::memcpy(stage + static_cast<size_t>(j) * rec.stride + rec.offset[i],
                            static_cast<const uint8_t*>(parts[i]->data) + static_cast<size_t>(expert) * rec.bytes[i],
                            rec.bytes[i]);
        }
        cuda_check(cudaMemcpy(u.base + static_cast<size_t>(s0) * rec.stride, stage, static_cast<size_t>(n) * rec.stride,
                              cudaMemcpyHostToDevice),
                   "upload_exps_record");
    }
}

struct KvWantedRanges {
    std::vector<KvRange*> ranges;
    std::vector<size_t> bytes;
};

template <class SeqT, class KCellFn, class VCellFn>
KvWantedRanges kv_pages_wanted(SeqT& s, uint32_t n_attn, KCellFn&& k_one, VCellFn&& v_one, int64_t cap) {
    KvWantedRanges w;
    const size_t cells = static_cast<size_t>(std::min<int64_t>(cap, s.kv_hot));
    for (uint32_t i = 0; i < n_attn; ++i) {
        KvRange& k = (*s.kv_ranges)[2 * i];
        KvRange& v = (*s.kv_ranges)[2 * i + 1];
        if (k.id >= 0) w.ranges.push_back(&k), w.bytes.push_back(cells * k_one(i));
        if (v.id >= 0) w.ranges.push_back(&v), w.bytes.push_back(cells * v_one(i));
    }
    return w;
}

template <class SeqT, class KCellFn, class VCellFn>
void kv_pages_bind(SeqT& s, uint32_t n_attn, KCellFn&& k_one, VCellFn&& v_one, int64_t cap) {
    const size_t cells = static_cast<size_t>(std::min<int64_t>(cap, s.kv_hot));
    for (uint32_t i = 0; i < n_attn; ++i) {
        const KvRange& k = (*s.kv_ranges)[2 * i];
        const KvRange& v = (*s.kv_ranges)[2 * i + 1];
        if (k.id >= 0) s.kv_k[i].bind(s.kv_pages->base(k), cells * k_one(i));
        if (v.id >= 0) s.kv_v[i].bind(s.kv_pages->base(v), cells * v_one(i));
    }
}

inline int64_t paged_kv_target_cells(int64_t cur_cap, int64_t hot, int64_t max_ctx, int64_t init_step,
                                     int64_t needed_pos) {
    const bool cold = cur_cap <= 0;
    const int64_t start = cold ? backend::kv_step_init(max_ctx, init_step) : cur_cap;
    const int64_t want = std::min(needed_pos, max_ctx);
    const int64_t next = want > start ? backend::kv_next_step(start, want, max_ctx, init_step) : start;
    return std::min(next, hot);
}

inline int kv_range_delta_pages(const tona::backend::PagePool& books, const std::vector<KvRange>* ranges, size_t idx,
                                size_t bytes, size_t granule) {
    if (bytes == 0) return 0;
    const int id = (ranges && idx < ranges->size()) ? (*ranges)[idx].id : -1;
    const int mapped = id >= 0 ? books.mapped(id) : 0;
    return std::max(0, static_cast<int>((bytes + granule - 1) / granule) - mapped);
}

// Check whether the page delta to reach `new_cells` fits in SlotPool free + stealable pages (plan_take).
inline bool kv_pages_delta_fits(SlotPool& pool, const std::vector<KvRange>* ranges, const std::vector<size_t>& k_cells,
                                const std::vector<size_t>& v_cells, int64_t new_cells) {
    if (pool.pages().faulted()) return false;
    const size_t g = pool.pages().granule();
    if (g == 0) return false;
    const size_t cells = static_cast<size_t>(std::max<int64_t>(0, new_cells));
    const tona::backend::PagePool& books = pool.pages().books_const();
    int need = 0;
    for (size_t i = 0; i < k_cells.size(); ++i) {
        need += kv_range_delta_pages(books, ranges, 2 * i, cells * k_cells[i], g);
        if (i < v_cells.size()) need += kv_range_delta_pages(books, ranges, 2 * i + 1, cells * v_cells[i], g);
    }
    if (need == 0) return true;
    return tona::backend::plan_take(need, books.free_pages(), pool.pages_now(), pool.least_now()).ok;
}

template <class SeqT>
void kv_pages_release_seq(SeqT& s) {
    if (s.kv_pages == nullptr || s.kv_ranges == nullptr) return;
    std::vector<KvRange*> rs;
    std::vector<size_t> bytes;
    for (KvRange& r : *s.kv_ranges)
        if (r.id >= 0) rs.push_back(&r), bytes.push_back(0);
    s.kv_pages->shrink(rs, bytes);
}

}  // namespace tona::cuda
