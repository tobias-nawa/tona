// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The MTP head in a stashed conversation (host only, shared by the CUDA models that keep a head: Ornith, Coder, Qwen
// 4). The snapshot carries the head's K and V rows as two more planes after the trunk's, the saved h and the tracker's
// two integers in the tail of `state`, and for an indexer head its pool as one more pool plane. A restore then
// continues where the conversation stood instead of computing every entry of the head again (pos / BMAX passes with
// h = 0 for all but the last, which lowers the drafts for the rest of the chat).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace tona::backend {

// The tracker's two integers (HeadSaved) that a snapshot carries behind the state
inline constexpr size_t kHeadSavedBytes = 2 * sizeof(int64_t);

// What one head adds to a snapshot, from the head's own format: the bytes of one position in its K tensor and in its V
// tensor (F16: K and V of equal size; int8: one row of both in K, V has none, as in the trunk), and `saved` bytes of
// the saved h and, for an indexer head, the saved raw rows of the open block
struct HeadStashShape {
    size_t k = 0;
    size_t v = 0;
    size_t saved = 0;
    bool present() const { return k > 0; }
    size_t row() const { return k + v; }
    // The tracker's saved_valid and saved_hlast_pos, then the saved rows
    size_t fixed() const { return present() ? kHeadSavedBytes + saved : 0; }
};

// What a backend's restore accepts: the context it runs with and the head a snapshot may carry (HeadStashShape{}: the
// trunk only). Both are required: a restore that leaves the head out refuses every snapshot that has one.
struct SnapLimits {
    SnapLimits(int64_t ctx, const HeadStashShape& head_shape) : max_ctx(ctx), head(head_shape) {}
    int64_t max_ctx;
    HeadStashShape head;
};

// The planes of a snapshot of the model followed by the head's K and V
inline std::vector<size_t> planes_with_head(std::vector<size_t> trunk, const HeadStashShape& head) {
    trunk.reserve(trunk.size() + 2);
    if (head.k > 0) trunk.push_back(head.k);
    if (head.v > 0) trunk.push_back(head.v);
    return trunk;
}

// Bytes of a snapshot at pos: the fixed part, the rows and the pools, with or without the head
inline size_t stash_bytes_with(size_t recurrent, size_t pos, size_t trunk_row, size_t pools,
                               const HeadStashShape& head) {
    return recurrent + head.fixed() + pos * (trunk_row + head.row()) + pools;
}

// Which parts a snapshot holds
enum class HeadIn {
    kNone,    // trunk only: the head computes its entries again
    kHead,    // trunk and head
    kInvalid  // sizes that fit neither
};

// A snapshot of `pos` positions with `state` and `kv` bytes against this backend's sizes. A backend without a head
// accepts only the trunk-only form: it cannot check a head's rows.
inline HeadIn classify_snapshot(size_t state, size_t kv, size_t pos, size_t recurrent, size_t trunk_row,
                                const HeadStashShape& head) {
    if (state == recurrent && kv == pos * trunk_row) return HeadIn::kNone;
    if (head.present() && state == recurrent + head.fixed() && kv == pos * (trunk_row + head.row()))
        return HeadIn::kHead;
    return HeadIn::kInvalid;
}

struct HeadSaved {
    int64_t valid = 0;
    int64_t hlast_pos = -1;
};

inline void put_head_saved(uint8_t* dst, const HeadSaved& s) {
    std::memcpy(dst, &s.valid, sizeof(int64_t));
    std::memcpy(dst + sizeof(int64_t), &s.hlast_pos, sizeof(int64_t));
}

// Rows [row0, row0 + rows) of a head plane, `width` bytes each, in `dst`: the rows from `valid` on are zeroed. At the
// restore point the head has not computed them, and the device holds there what a rewound pass left or memory that was
// never written, which is not a function of the tokens. Zeroing the host copy costs no device pass; with it the
// bytes of a head plane depend on the prefix and the checkpoints can share them (prefix_store.cpp compares the bytes).
inline void zero_unwritten_rows(uint8_t* dst, size_t row0, size_t rows, size_t width, int64_t valid) {
    const size_t first = std::max<int64_t>(valid, static_cast<int64_t>(row0)) - static_cast<int64_t>(row0);
    if (first < rows) std::memset(dst + first * width, 0, (rows - first) * width);
}

// The head's planes of a whole snapshot (trunk rows first, plane after plane), as stash() writes them
inline void zero_unwritten_head_rows(uint8_t* kv, size_t pos, size_t trunk_row, const HeadStashShape& head,
                                     int64_t valid) {
    if (!head.present()) return;
    zero_unwritten_rows(kv + pos * trunk_row, 0, pos, head.k, valid);
    if (head.v > 0) zero_unwritten_rows(kv + pos * (trunk_row + head.k), 0, pos, head.v, valid);
}

inline HeadSaved get_head_saved(const uint8_t* src) {
    HeadSaved s;
    std::memcpy(&s.valid, src, sizeof(int64_t));
    std::memcpy(&s.hlast_pos, src + sizeof(int64_t), sizeof(int64_t));
    return s;
}

}  // namespace tona::backend
