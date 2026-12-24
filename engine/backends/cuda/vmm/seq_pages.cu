// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The KV of an Ornith sequence on pages of the pool: a reserved range per layer and tensor, mapped to the cells reached
// (seq.h, vmm/kv_pages.h). The base of a range never changes, so the buffers keep their pointers and a growth copies
// nothing.
#include <algorithm>

#include "backends/cuda/seq.h"

namespace tona::cuda {
namespace {

// Ranges 2i and 2i+1 are the K and V tensors of attention layer i; a tensor without bytes (int8 rows keep V in K) has
// none
struct Wanted {
    std::vector<KvRange*> ranges;
    std::vector<size_t> bytes;
};

Wanted wanted_of(SeqState& s, const SeqLayout& l, int64_t cap) {
    Wanted w;
    const size_t cells = static_cast<size_t>(std::min<int64_t>(cap, s.kv_hot));
    for (uint32_t i = 0; i < l.n_attn; ++i) {
        KvRange& k = (*s.kv_ranges)[2 * i];
        KvRange& v = (*s.kv_ranges)[2 * i + 1];
        if (k.id >= 0) w.ranges.push_back(&k), w.bytes.push_back(cells * l.kv_k_one());
        if (v.id >= 0) w.ranges.push_back(&v), w.bytes.push_back(cells * l.kv_v_one());
    }
    return w;
}

void bind_to_ranges(SeqState& s, const SeqLayout& l, int64_t cap) {
    const size_t cells = static_cast<size_t>(std::min<int64_t>(cap, s.kv_hot));
    for (uint32_t i = 0; i < l.n_attn; ++i) {
        const KvRange& k = (*s.kv_ranges)[2 * i];
        const KvRange& v = (*s.kv_ranges)[2 * i + 1];
        s.kv_k[i].bind(s.kv_pages->base(k), cells * l.kv_k_one());
        if (v.id >= 0) s.kv_v[i].bind(s.kv_pages->base(v), cells * l.kv_v_one());
    }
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
    Wanted w = wanted_of(s, l, s.kv_cap);
    if (!pages->ensure(w.ranges, w.bytes)) {
        s.kv_pages = nullptr, s.kv_ranges = nullptr;
        return false;
    }
    bind_to_ranges(s, l, s.kv_cap);
    return true;
}

bool kv_pages_grow(SeqState& s, const SeqLayout& l, int64_t new_cap) {
    Wanted w = wanted_of(s, l, new_cap);
    if (!s.kv_pages->ensure(w.ranges, w.bytes)) return false;
    bind_to_ranges(s, l, new_cap);
    s.kv_cap = new_cap;
    return true;
}

void kv_pages_shrink(SeqState& s, const SeqLayout& l, int64_t cap) {
    Wanted w = wanted_of(s, l, cap);
    s.kv_pages->shrink(w.ranges, w.bytes);
    bind_to_ranges(s, l, cap);
    s.kv_cap = cap;
}

void release_seq_kv(SeqState& s) {
    if (s.kv_pages == nullptr) return;
    std::vector<KvRange*> rs;
    std::vector<size_t> bytes;
    for (KvRange& r : *s.kv_ranges)
        if (r.id >= 0) rs.push_back(&r), bytes.push_back(0);
    s.kv_pages->shrink(rs, bytes);
}

}  // namespace tona::cuda
