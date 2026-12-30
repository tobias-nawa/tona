// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The KV cache of a Coder (qwen4exp) sequence on pages of the pool (q4_seq.h, vmm/kv_pages.h).
#include <algorithm>

#include "backends/cuda/models/qwen4exp/q4_seq.h"
#include "backends/cuda/vmm/pool_helpers.h"

namespace tona::cuda {
namespace {

auto q4_k_cell(const Q4SeqLayout& l) {
    return [&l](uint32_t) { return l.kv_k_one(); };
}
auto q4_v_cell(const Q4SeqLayout& l) {
    return [&l](uint32_t) { return l.kv_v_one(); };
}

}  // namespace

bool q4_kv_pages_make(Q4SeqState& s, const Q4SeqLayout& l, int64_t max_ctx, KvPages* pages, size_t slot) {
    if (l.n_qsa == 0 || s.kv_hot <= 0) return false;
    std::vector<KvRange>& rs = pages->ranges_for(slot);
    if (rs.empty()) {
        const size_t full = static_cast<size_t>(std::min<int64_t>(max_ctx, s.kv_hot));
        for (uint32_t i = 0; i < l.n_qsa; ++i) {
            rs.push_back(pages->reserve(full * l.kv_k_one()));
            rs.push_back(pages->reserve(full * l.kv_v_one()));
        }
    }
    s.kv_pages = pages;
    s.kv_ranges = &rs;
    KvWantedRanges w = kv_pages_wanted(s, l.n_qsa, q4_k_cell(l), q4_v_cell(l), s.kv_cap);
    if (!pages->ensure(w.ranges, w.bytes)) {
        s.kv_pages = nullptr, s.kv_ranges = nullptr;
        return false;
    }
    kv_pages_bind(s, l.n_qsa, q4_k_cell(l), q4_v_cell(l), s.kv_cap);
    return true;
}

bool q4_kv_pages_grow(Q4SeqState& s, const Q4SeqLayout& l, int64_t new_cap) {
    KvWantedRanges w = kv_pages_wanted(s, l.n_qsa, q4_k_cell(l), q4_v_cell(l), new_cap);
    if (!s.kv_pages->ensure(w.ranges, w.bytes)) return false;
    kv_pages_bind(s, l.n_qsa, q4_k_cell(l), q4_v_cell(l), new_cap);
    s.kv_cap = new_cap;
    return true;
}

bool q4_kv_pages_shrink(Q4SeqState& s, const Q4SeqLayout& l, int64_t cap) {
    KvWantedRanges w = kv_pages_wanted(s, l.n_qsa, q4_k_cell(l), q4_v_cell(l), cap);
    if (!s.kv_pages->shrink(w.ranges, w.bytes)) return false;
    kv_pages_bind(s, l.n_qsa, q4_k_cell(l), q4_v_cell(l), cap);
    s.kv_cap = cap;
    return true;
}

void release_q4_seq_kv(Q4SeqState& s) { kv_pages_release_seq(s); }

}  // namespace tona::cuda
