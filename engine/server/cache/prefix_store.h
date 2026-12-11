// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Refcounted KV and indexer-pool prefix segments shared across stashed checkpoints.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/backend_types.h"

namespace tona::server {

// Default minimum shared prefix length worth splitting out into a refcounted segment (tokens).
// Skips trivial chat-template openers (~5-20 tokens) while catching shared system prompts and fork checkpoints.
constexpr size_t kDefaultMinPrefixTokens = 256;

// 128-bit prefix identity: two independent FNV-1a passes over (fingerprint, start_tok, end_tok, tokens[0..end_tok)).
struct SegHash {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool operator==(const SegHash&) const = default;
};

// Range descriptor for slicing plane-major KV or pool buffers.
struct SliceRange {
    size_t base = 0;   // first token/row stored in the source buffer
    size_t total = 0;  // total tokens/rows stored in the source buffer
    size_t start = 0;  // inclusive start of the extracted sub-range
    size_t end = 0;    // exclusive end of the extracted sub-range
};

// Deterministic 128-bit identity for segment [start_tok .. end_tok) within full prefix tokens[0 .. end_tok).
SegHash compute_seg_hash(uint64_t fingerprint, size_t start_tok, size_t end_tok, const int32_t* prefix_tokens);

// One immutable refcounted slice of KV and complete indexer-pool rows covering [start_tok .. end_tok).
// Planes stay in the same plane-major order as HostSnap::kv and HostSnap::pool.
struct KvSegment {
    SegHash id;
    size_t start_tok = 0;
    size_t end_tok = 0;
    size_t pool_start_row = 0;
    size_t pool_end_row = 0;
    backend::Bytes kv;
    backend::Bytes pool;

    size_t tokens() const { return end_tok - start_tok; }
    size_t pool_rows() const { return pool_end_row - pool_start_row; }
    size_t bytes() const { return kv.size() + pool.size(); }
};

// Stashed snapshot backed by zero or more shared prefix segments plus a private suffix.
// When segments.empty(), `local` is a complete HostSnap (zero-copy unstash fast path).
// When !segments.empty(), `local.kv` holds only tokens [prefix_tokens .. pos) and
// `local.pool` holds only rows [pool_prefix_rows .. total_pool_rows).
struct SharedSnap {
    backend::HostSnap local;
    std::vector<std::shared_ptr<const KvSegment>> segments;
    size_t prefix_tokens = 0;
    size_t pool_prefix_rows = 0;
    size_t total_pool_rows = 0;

    bool shared() const { return !segments.empty(); }
    size_t private_bytes() const { return local.bytes(); }
    size_t logical_bytes() const {
        size_t b = local.bytes();
        for (const auto& s : segments) b += s->bytes();
        return b;
    }
};

struct StashStats {
    size_t entries = 0;
    size_t shared_segments = 0;
    size_t held_bytes = 0;
    size_t logical_bytes = 0;
    size_t saved_bytes = 0;
};

struct StashAccounting {
    StashStats stats;
    size_t evictable_bytes = 0;
};

// Validates that `snap` conforms to `layout` and writes the per-plane pool row count into `total_pool_rows`.
bool snap_matches_layout(const backend::HostSnap& snap, const backend::SnapLayout& layout, size_t& total_pool_rows);

// Aligns a token prefix length down to the layout's pool block granularity (1 when no pool).
size_t align_prefix_tokens(size_t raw_lcp, const backend::SnapLayout& layout);

// Complete pool rows covered by an aligned prefix of `aligned_tokens` tokens.
size_t prefix_pool_rows(size_t aligned_tokens, const backend::SnapLayout& layout);

// Bytes of KV plus complete pool rows for a prefix of `aligned_tokens` tokens under `layout`.
size_t prefix_segment_bytes(size_t aligned_tokens, const backend::SnapLayout& layout);

// Extracts KV slice [r.start .. r.end) from a plane-major buffer covering [r.base .. r.base + r.total).
backend::Bytes slice_kv_planes(const backend::Bytes& src, const SliceRange& r, const std::vector<size_t>& plane_bytes);

// Extracts pool slice [r.start .. r.end) from a plane-major buffer covering [r.base .. r.base + r.total).
backend::Bytes slice_pool_planes(const backend::Bytes& src, const SliceRange& r, size_t planes, size_t row_bytes);

// Reconstructs a full byte-identical HostSnap from `snap`.
backend::HostSnap materialize_snap(const SharedSnap& snap, const backend::SnapLayout& layout);

// Builds a SharedSnap from `raw` by sharing the longest matching aligned prefix (>= min_prefix_tokens) with `peers`.
// Existing entries in `peers` may have their suffix promoted or a shared segment split in place so no duplicate
// KV/pool bytes remain across the peer set.
SharedSnap dedup_insert(backend::HostSnap raw, const std::vector<SharedSnap*>& peers, const backend::SnapLayout& layout,
                        uint64_t fingerprint, size_t min_prefix_tokens = kDefaultMinPrefixTokens);

// Promotes the aligned suffix [prefix_tokens .. aligned(pos)) of `snap` into a trailing KvSegment when at least
// `min_prefix_tokens` long. Used before SSD serialization so later checkpoints reuse the segment file directly.
bool promote_suffix_to_segment(SharedSnap& snap, const backend::SnapLayout& layout, uint64_t fingerprint,
                               size_t min_prefix_tokens = kDefaultMinPrefixTokens);

// Estimates how many bytes of `tokens` will be shared with `peers` (for budget checks before GPU stash).
size_t estimate_shared_bytes(const std::vector<int32_t>& tokens, const std::vector<const SharedSnap*>& peers,
                             const backend::SnapLayout& layout, size_t min_prefix_tokens = kDefaultMinPrefixTokens);

// Computes deduplicated RAM accounting across `entries`. `extra_private_bytes[i]` adds non-snap private bytes
// (such as logits) for entry i. If `pinned != nullptr`, `evictable_bytes` excludes `pinned` and its segments.
StashAccounting compute_stash_accounting(const std::vector<const SharedSnap*>& entries,
                                         const std::vector<size_t>& extra_private_bytes, const SharedSnap* pinned);

}  // namespace tona::server
