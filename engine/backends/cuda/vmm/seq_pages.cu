// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The KV of an Ornith sequence on pages of the pool: a reserved range per layer and tensor, mapped to the cells reached
// (seq.h, vmm/kv_pages.h). The base of a range never changes, so the buffers keep their pointers and a growth copies
// nothing.
#include <algorithm>

#include "backends/cuda/seq.h"
#include "backends/cuda/vmm/pool_helpers.h"

namespace tona::cuda {
namespace {

auto q35_k_cell(const SeqLayout& l) {
    return [&l](uint32_t) { return l.kv_k_one(); };
}
auto q35_v_cell(const SeqLayout& l) {
    return [&l](uint32_t) { return l.kv_v_one(); };
}

}  // namespace

bool kv_pages_make(SeqState& s, const SeqLayout& l, int64_t max_ctx, KvPages* pages, size_t slot) {
    if (l.n_attn == 0 || s.kv_hot <= 0) return false;
    std::vector<KvRange>& rs = pages->ranges_for(slot);
    if (rs.empty()) {
        const size_t full = static_cast<size_t>(std::min<int64_t>(max_ctx, s.kv_hot));
        for (uint32_t i = 0; i < l.n_attn; ++i) {
            rs.push_back(pages->reserve(full * l.kv_k_one()));
            rs.push_back(pages->reserve(full * l.kv_v_one()));
        }
    }
    s.kv_pages = pages;
    s.kv_ranges = &rs;
    KvWantedRanges w = kv_pages_wanted(s, l.n_attn, q35_k_cell(l), q35_v_cell(l), s.kv_cap);
    if (!pages->ensure(w.ranges, w.bytes)) {
        s.kv_pages = nullptr, s.kv_ranges = nullptr;
        return false;
    }
    kv_pages_bind(s, l.n_attn, q35_k_cell(l), q35_v_cell(l), s.kv_cap);
    return true;
}

bool kv_pages_grow(SeqState& s, const SeqLayout& l, int64_t new_cap) {
    KvWantedRanges w = kv_pages_wanted(s, l.n_attn, q35_k_cell(l), q35_v_cell(l), new_cap);
    if (!s.kv_pages->ensure(w.ranges, w.bytes)) return false;
    kv_pages_bind(s, l.n_attn, q35_k_cell(l), q35_v_cell(l), new_cap);
    s.kv_cap = new_cap;
    return true;
}

bool kv_pages_shrink(SeqState& s, const SeqLayout& l, int64_t cap) {
    KvWantedRanges w = kv_pages_wanted(s, l.n_attn, q35_k_cell(l), q35_v_cell(l), cap);
    if (!s.kv_pages->shrink(w.ranges, w.bytes)) return false;
    kv_pages_bind(s, l.n_attn, q35_k_cell(l), q35_v_cell(l), cap);
    s.kv_cap = cap;
    return true;
}

void release_seq_kv(SeqState& s) { kv_pages_release_seq(s); }

}  // namespace tona::cuda
