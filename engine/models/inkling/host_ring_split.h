// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Which experts of a layer are in VRAM and which are in the host block, and where each one lies: the one function
// that the loader of the expert tensors and the device ring (host_ring.h) both use, so that both name the same bytes.
// The most picked experts stay in VRAM (their rank in the pick order is their place there), the host block holds all
// the others in index order. All inputs are plain numbers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tona::inkling {

struct ExpertSplit {
    std::vector<int> vram_slot;  // per expert id: its place in the VRAM block, or -1 when it is in the host block
    std::vector<int> host_ids;   // the experts of the host block, by their place in it (index order)
};

// `hot_first`: the expert ids of the layer by pick count, most picked first (empty: the first `vram_experts` ids stay).
inline ExpertSplit split_experts(const std::vector<int>& hot_first, int vram_experts, int n_expert) {
    ExpertSplit s;
    s.vram_slot.assign((size_t)n_expert, -1);
    for (int i = 0; i < vram_experts; ++i) {
        const int e = hot_first.size() >= (size_t)vram_experts ? hot_first[(size_t)i] : i;
        s.vram_slot[(size_t)e] = i;
    }
    for (int e = 0; e < n_expert; ++e)
        if (s.vram_slot[(size_t)e] < 0) s.host_ids.push_back(e);
    return s;
}

// Byte offset of every expert inside the part [lo, hi) of the host block when the part sits in a ring slot; -1 for the
// experts that are not in the part.
inline std::vector<int64_t> ring_part_offsets(const ExpertSplit& s, int lo, int hi, int64_t expert_bytes) {
    std::vector<int64_t> off(s.vram_slot.size(), -1);
    for (int r = lo; r < hi; ++r) off[(size_t)s.host_ids[(size_t)r]] = (int64_t)(r - lo) * expert_bytes;
    return off;
}

// Byte offset of every expert inside the VRAM block; -1 for the experts of the host block.
inline std::vector<int64_t> resident_offsets(const ExpertSplit& s, int64_t expert_bytes) {
    std::vector<int64_t> off(s.vram_slot.size(), -1);
    for (size_t e = 0; e < off.size(); ++e)
        if (s.vram_slot[e] >= 0) off[e] = (int64_t)s.vram_slot[e] * expert_bytes;
    return off;
}

}  // namespace tona::inkling
