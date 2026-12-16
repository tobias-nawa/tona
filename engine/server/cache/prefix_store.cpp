// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Refcounted KV and indexer-pool prefix segments shared across stashed checkpoints.
#include "server/cache/prefix_store.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_set>
#include <utility>

#include "gguf/hasher.h"

namespace tona::server {

namespace {

// Second independent 64-bit FNV-1a offset basis (domain-separated from Hasher::BASIS) for 128-bit segment ids.
constexpr uint64_t kSegHashBasisHi = 0x9e3779b97f4a7c15ull ^ Hasher::BASIS;

bool mul_overflow(size_t a, size_t b, size_t& out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return true;
    out = a * b;
    return false;
}

size_t common_prefix_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    return static_cast<size_t>(std::mismatch(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(n), b.begin()).first -
                               a.begin());
}

bool kv_ranges_equal(const backend::Bytes& a, const SliceRange& ra, const backend::Bytes& b, const SliceRange& rb,
                     const std::vector<size_t>& planes) {
    const size_t len = ra.end - ra.start;
    if (len != rb.end - rb.start) return false;
    if (len == 0) return true;
    size_t off_a = 0, off_b = 0;
    for (const size_t w : planes) {
        const uint8_t* pa = a.data() + off_a + (ra.start - ra.base) * w;
        const uint8_t* pb = b.data() + off_b + (rb.start - rb.base) * w;
        if (std::memcmp(pa, pb, len * w) != 0) return false;
        off_a += ra.total * w;
        off_b += rb.total * w;
    }
    return true;
}

bool pool_ranges_equal(const backend::Bytes& a, const SliceRange& ra, const backend::Bytes& b, const SliceRange& rb,
                       const backend::SnapLayout& layout) {
    const size_t len = ra.end - ra.start;
    if (len != rb.end - rb.start) return false;
    if (len == 0 || layout.pool_planes == 0) return true;
    const size_t w = layout.pool_row_bytes;
    for (size_t i = 0; i < layout.pool_planes; ++i) {
        const uint8_t* pa = a.data() + (i * ra.total + (ra.start - ra.base)) * w;
        const uint8_t* pb = b.data() + (i * rb.total + (rb.start - rb.base)) * w;
        if (std::memcmp(pa, pb, len * w) != 0) return false;
    }
    return true;
}

bool peer_prefix_matches_raw(const SharedSnap& peer, const backend::HostSnap& raw, size_t raw_pool_rows,
                             size_t prefix_tok, const backend::SnapLayout& layout) {
    const size_t raw_tok = raw.tokens.size();
    for (const auto& seg : peer.segments) {
        if (seg->start_tok >= prefix_tok) break;
        const size_t end = std::min(seg->end_tok, prefix_tok);
        const SliceRange r_seg{seg->start_tok, seg->tokens(), seg->start_tok, end};
        const SliceRange r_raw{0, raw_tok, seg->start_tok, end};
        if (!kv_ranges_equal(seg->kv, r_seg, raw.kv, r_raw, layout.kv_plane_bytes)) return false;
        const size_t p_end = prefix_pool_rows(end, layout);
        const SliceRange pr_seg{seg->pool_start_row, seg->pool_rows(), seg->pool_start_row, p_end};
        const SliceRange pr_raw{0, raw_pool_rows, seg->pool_start_row, p_end};
        if (!pool_ranges_equal(seg->pool, pr_seg, raw.pool, pr_raw, layout)) return false;
    }
    if (prefix_tok <= peer.prefix_tokens) return true;
    const size_t peer_suf_tok = peer.local.tokens.size() - peer.prefix_tokens;
    const SliceRange r_peer{peer.prefix_tokens, peer_suf_tok, peer.prefix_tokens, prefix_tok};
    const SliceRange r_raw{0, raw_tok, peer.prefix_tokens, prefix_tok};
    if (!kv_ranges_equal(peer.local.kv, r_peer, raw.kv, r_raw, layout.kv_plane_bytes)) return false;
    const size_t p_end = prefix_pool_rows(prefix_tok, layout);
    const size_t peer_suf_rows = peer.total_pool_rows - peer.pool_prefix_rows;
    const SliceRange pr_peer{peer.pool_prefix_rows, peer_suf_rows, peer.pool_prefix_rows, p_end};
    const SliceRange pr_raw{0, raw_pool_rows, peer.pool_prefix_rows, p_end};
    return pool_ranges_equal(peer.local.pool, pr_peer, raw.pool, pr_raw, layout);
}

std::shared_ptr<KvSegment> make_segment(uint64_t fp, const int32_t* prefix_tokens, size_t start_tok, size_t end_tok,
                                        const backend::SnapLayout& layout) {
    auto seg = std::make_shared<KvSegment>();
    seg->id = compute_seg_hash(fp, start_tok, end_tok, prefix_tokens);
    seg->start_tok = start_tok;
    seg->end_tok = end_tok;
    seg->pool_start_row = prefix_pool_rows(start_tok, layout);
    seg->pool_end_row = prefix_pool_rows(end_tok, layout);
    return seg;
}

void split_segment_in_peers(const std::shared_ptr<const KvSegment>& target, size_t split_tok,
                            const int32_t* full_tokens, const std::vector<SharedSnap*>& peers,
                            const backend::SnapLayout& layout, uint64_t fp) {
    auto left = make_segment(fp, full_tokens, target->start_tok, split_tok, layout);
    auto right = make_segment(fp, full_tokens, split_tok, target->end_tok, layout);
    left->kv = slice_kv_planes(target->kv, {target->start_tok, target->tokens(), target->start_tok, split_tok},
                               layout.kv_plane_bytes);
    right->kv = slice_kv_planes(target->kv, {target->start_tok, target->tokens(), split_tok, target->end_tok},
                                layout.kv_plane_bytes);
    if (layout.pool_planes > 0) {
        const SliceRange rl{target->pool_start_row, target->pool_rows(), left->pool_start_row, left->pool_end_row};
        const SliceRange rr{target->pool_start_row, target->pool_rows(), right->pool_start_row, right->pool_end_row};
        left->pool = slice_pool_planes(target->pool, rl, layout.pool_planes, layout.pool_row_bytes);
        right->pool = slice_pool_planes(target->pool, rr, layout.pool_planes, layout.pool_row_bytes);
    }
    const KvSegment* raw_ptr = target.get();
    for (SharedSnap* p : peers) {
        for (auto it = p->segments.begin(); it != p->segments.end(); ++it) {
            if (it->get() != raw_ptr) continue;
            *it = left;
            p->segments.insert(it + 1, right);
            break;
        }
    }
}

void promote_peer_range(SharedSnap& peer, size_t target_tok, const backend::SnapLayout& layout, uint64_t fp) {
    const size_t base_tok = peer.prefix_tokens;
    const size_t total_tok = peer.local.tokens.size() - base_tok;
    auto seg = make_segment(fp, peer.local.tokens.data(), base_tok, target_tok, layout);
    seg->kv = slice_kv_planes(peer.local.kv, {base_tok, total_tok, base_tok, target_tok}, layout.kv_plane_bytes);
    peer.local.kv =
        slice_kv_planes(peer.local.kv, {base_tok, total_tok, target_tok, base_tok + total_tok}, layout.kv_plane_bytes);
    if (layout.pool_planes > 0) {
        const size_t base_row = peer.pool_prefix_rows;
        const size_t total_rows = peer.total_pool_rows - base_row;
        const size_t target_row = seg->pool_end_row;
        seg->pool = slice_pool_planes(peer.local.pool, {base_row, total_rows, base_row, target_row}, layout.pool_planes,
                                      layout.pool_row_bytes);
        peer.local.pool = slice_pool_planes(peer.local.pool, {base_row, total_rows, target_row, peer.total_pool_rows},
                                            layout.pool_planes, layout.pool_row_bytes);
        peer.pool_prefix_rows = target_row;
    }
    peer.segments.push_back(std::move(seg));
    peer.prefix_tokens = target_tok;
}

bool add_sz(size_t a, size_t b, size_t& out) {
    if (b > std::numeric_limits<size_t>::max() - a) return false;
    out = a + b;
    return true;
}

bool mul_sz(size_t a, size_t b, size_t& out) { return !mul_overflow(a, b, out); }

bool checked_kv_per_token(const backend::SnapLayout& layout, size_t& out) {
    out = 0;
    for (const size_t w : layout.kv_plane_bytes)
        if (!add_sz(out, w, out)) return false;
    return true;
}

bool copy_checked(backend::Bytes& dst, size_t& dst_off, const backend::Bytes& src, size_t src_off, size_t nb) {
    size_t dst_end = 0, src_end = 0;
    if (!add_sz(dst_off, nb, dst_end) || !add_sz(src_off, nb, src_end)) return false;
    if (dst_end > dst.size() || src_end > src.size()) return false;
    if (nb > 0) std::memcpy(dst.data() + dst_off, src.data() + src_off, nb);
    dst_off = dst_end;
    return true;
}

void reassemble_kv(const SharedSnap& snap, const backend::SnapLayout& layout, backend::Bytes& out) {
    out.clear();
    const size_t total_tok = snap.local.tokens.size();
    size_t kv_per_tok = 0, total_bytes = 0;
    if (snap.prefix_tokens > total_tok || !checked_kv_per_token(layout, kv_per_tok) ||
        !mul_sz(total_tok, kv_per_tok, total_bytes))
        return;
    out.resize(total_bytes);
    size_t dst_plane_off = 0, suf_off = 0;
    const size_t suf_tok = total_tok - snap.prefix_tokens;
    std::vector<size_t> seg_off(snap.segments.size(), 0);
    for (const size_t w : layout.kv_plane_bytes) {
        size_t pos_off = dst_plane_off, plane_bytes = 0;
        for (size_t j = 0; j < snap.segments.size(); ++j) {
            size_t nb = 0;
            if (!mul_sz(snap.segments[j]->tokens(), w, nb) ||
                !copy_checked(out, pos_off, snap.segments[j]->kv, seg_off[j], nb))
                return out.clear();
            seg_off[j] += nb;
        }
        size_t nb = 0;
        if (!mul_sz(suf_tok, w, nb) || !copy_checked(out, pos_off, snap.local.kv, suf_off, nb) ||
            !mul_sz(total_tok, w, plane_bytes) || !add_sz(dst_plane_off, plane_bytes, dst_plane_off))
            return out.clear();
        suf_off += nb;
    }
}

void reassemble_pool(const SharedSnap& snap, const backend::SnapLayout& layout, backend::Bytes& out) {
    out.clear();
    if (layout.pool_planes == 0 || snap.total_pool_rows == 0) return;
    const size_t w = layout.pool_row_bytes;
    const size_t total_rows = snap.total_pool_rows;
    size_t plane_bytes = 0, total_bytes = 0;
    if (snap.pool_prefix_rows > total_rows || !mul_sz(total_rows, w, plane_bytes) ||
        !mul_sz(layout.pool_planes, plane_bytes, total_bytes))
        return;
    const size_t suf_rows = total_rows - snap.pool_prefix_rows;
    out.resize(total_bytes);
    for (size_t i = 0; i < layout.pool_planes; ++i) {
        size_t pos_off = i * plane_bytes;
        for (const auto& seg : snap.segments) {
            size_t nb = 0, src_off = 0;
            if (!mul_sz(seg->pool_rows(), w, nb) || !mul_sz(i, nb, src_off) ||
                !copy_checked(out, pos_off, seg->pool, src_off, nb))
                return out.clear();
        }
        size_t nb = 0, src_off = 0;
        if (!mul_sz(suf_rows, w, nb) || !mul_sz(i, nb, src_off) ||
            !copy_checked(out, pos_off, snap.local.pool, src_off, nb))
            return out.clear();
    }
}

std::pair<SharedSnap*, size_t> find_best_peer(const std::vector<SharedSnap*>& peers, const std::vector<int32_t>& tokens,
                                              const backend::SnapLayout& layout) {
    SharedSnap* best = nullptr;
    size_t best_p = 0;
    for (SharedSnap* peer : peers) {
        if (!peer) continue;
        if (!peer->shared()) {
            size_t peer_rows = 0;
            if (!snap_matches_layout(peer->local, layout, peer_rows)) continue;
            peer->total_pool_rows = peer_rows;
        }
        const size_t p = align_prefix_tokens(common_prefix_len(peer->local.tokens, tokens), layout);
        if (p > best_p) best = peer, best_p = p;
    }
    return {best, best_p};
}

void ensure_peer_boundary(SharedSnap& best, size_t target_tok, const std::vector<SharedSnap*>& peers,
                          const backend::SnapLayout& layout, uint64_t fp) {
    if (target_tok > best.prefix_tokens) {
        promote_peer_range(best, target_tok, layout, fp);
        return;
    }
    if (target_tok >= best.prefix_tokens) return;
    for (const auto& seg : best.segments) {
        if (seg->start_tok < target_tok && target_tok < seg->end_tok) {
            const std::shared_ptr<const KvSegment> target = seg;
            split_segment_in_peers(target, target_tok, best.local.tokens.data(), peers, layout, fp);
            return;
        }
    }
}

}  // namespace

SegHash compute_seg_hash(uint64_t fingerprint, size_t start_tok, size_t end_tok, const int32_t* prefix_tokens) {
    Hasher h_lo(Hasher::BASIS);
    Hasher h_hi(kSegHashBasisHi);
    for (Hasher* h : {&h_lo, &h_hi}) {
        h->value(fingerprint);
        h->value(static_cast<uint64_t>(start_tok));
        h->value(static_cast<uint64_t>(end_tok));
        if (end_tok > 0 && prefix_tokens != nullptr) h->bytes(prefix_tokens, end_tok * sizeof(int32_t));
    }
    return {h_lo.digest(), h_hi.digest()};
}

bool snap_matches_layout(const backend::HostSnap& snap, const backend::SnapLayout& layout, size_t& total_pool_rows) {
    total_pool_rows = 0;
    if (!layout.splittable() || snap.pos < 0 || snap.tokens.size() != static_cast<size_t>(snap.pos)) return false;
    size_t row_sum = 0;
    for (const size_t w : layout.kv_plane_bytes) {
        if (w == 0 || w > std::numeric_limits<size_t>::max() - row_sum) return false;
        row_sum += w;
    }
    size_t need_kv = 0;
    if (mul_overflow(static_cast<size_t>(snap.pos), row_sum, need_kv) || snap.kv.size() != need_kv) return false;
    if (layout.pool_planes == 0) return snap.pool.empty();
    if (layout.pool_row_bytes == 0 || layout.pool_block == 0) return false;
    size_t one_row_all_planes = 0;
    if (mul_overflow(layout.pool_planes, layout.pool_row_bytes, one_row_all_planes)) return false;
    if (snap.pool.size() % one_row_all_planes != 0) return false;
    total_pool_rows = snap.pool.size() / one_row_all_planes;
    return total_pool_rows >= static_cast<size_t>(snap.pos) / layout.pool_block;
}

size_t align_prefix_tokens(size_t raw_lcp, const backend::SnapLayout& layout) {
    if (layout.pool_planes == 0 || layout.pool_block <= 1) return raw_lcp;
    return (raw_lcp / layout.pool_block) * layout.pool_block;
}

size_t prefix_pool_rows(size_t aligned_tokens, const backend::SnapLayout& layout) {
    if (layout.pool_planes == 0 || layout.pool_block == 0) return 0;
    return aligned_tokens / layout.pool_block;
}

size_t prefix_segment_bytes(size_t aligned_tokens, const backend::SnapLayout& layout) {
    const size_t kv_b = aligned_tokens * layout.kv_bytes_per_token();
    const size_t pool_b = prefix_pool_rows(aligned_tokens, layout) * layout.pool_planes * layout.pool_row_bytes;
    return kv_b + pool_b;
}

backend::Bytes slice_kv_planes(const backend::Bytes& src, const SliceRange& r, const std::vector<size_t>& plane_bytes) {
    const size_t sub_len = r.end - r.start;
    if (sub_len == 0) return {};
    size_t row_sum = 0;
    for (const size_t w : plane_bytes) row_sum += w;
    backend::Bytes out;
    out.resize(sub_len * row_sum);
    size_t src_off = 0, dst_off = 0;
    const size_t rel = r.start - r.base;
    for (const size_t w : plane_bytes) {
        std::memcpy(out.data() + dst_off, src.data() + src_off + rel * w, sub_len * w);
        src_off += r.total * w;
        dst_off += sub_len * w;
    }
    return out;
}

backend::Bytes slice_pool_planes(const backend::Bytes& src, const SliceRange& r, size_t planes, size_t row_bytes) {
    const size_t sub_len = r.end - r.start;
    if (sub_len == 0 || planes == 0 || row_bytes == 0) return {};
    backend::Bytes out;
    out.resize(planes * sub_len * row_bytes);
    const size_t rel = r.start - r.base;
    for (size_t i = 0; i < planes; ++i) {
        const size_t s_off = (i * r.total + rel) * row_bytes;
        const size_t d_off = i * sub_len * row_bytes;
        std::memcpy(out.data() + d_off, src.data() + s_off, sub_len * row_bytes);
    }
    return out;
}

backend::HostSnap materialize_snap(const SharedSnap& snap, const backend::SnapLayout& layout) {
    if (!snap.shared()) return snap.local;
    backend::HostSnap full;
    full.tokens = snap.local.tokens;
    full.image_tags = snap.local.image_tags;
    full.pos = snap.local.pos;
    full.commit = snap.local.commit;
    full.parity = snap.local.parity;
    full.rope_delta = snap.local.rope_delta;
    full.state = snap.local.state;
    full.dring = snap.local.dring;
    reassemble_kv(snap, layout, full.kv);
    reassemble_pool(snap, layout, full.pool);
    return full;
}

SharedSnap dedup_insert(backend::HostSnap raw, const std::vector<SharedSnap*>& peers, const backend::SnapLayout& layout,
                        uint64_t fingerprint, size_t min_prefix_tokens) {
    size_t total_pool_rows = 0;
    if (!snap_matches_layout(raw, layout, total_pool_rows)) return {std::move(raw), {}, 0, 0, 0};
    const auto [best, best_p] = find_best_peer(peers, raw.tokens, layout);
    if (!best || best_p < min_prefix_tokens || !peer_prefix_matches_raw(*best, raw, total_pool_rows, best_p, layout))
        return {std::move(raw), {}, 0, 0, total_pool_rows};
    ensure_peer_boundary(*best, best_p, peers, layout, fingerprint);
    SharedSnap out;
    out.total_pool_rows = total_pool_rows;
    for (const auto& seg : best->segments) {
        if (seg->end_tok > best_p) break;
        out.segments.push_back(seg);
    }
    out.prefix_tokens = best_p;
    out.pool_prefix_rows = prefix_pool_rows(best_p, layout);
    const size_t raw_tok = raw.tokens.size();
    raw.kv = slice_kv_planes(raw.kv, {0, raw_tok, best_p, raw_tok}, layout.kv_plane_bytes);
    if (layout.pool_planes > 0)
        raw.pool = slice_pool_planes(raw.pool, {0, total_pool_rows, out.pool_prefix_rows, total_pool_rows},
                                     layout.pool_planes, layout.pool_row_bytes);
    out.local = std::move(raw);
    return out;
}

bool promote_suffix_to_segment(SharedSnap& snap, const backend::SnapLayout& layout, uint64_t fingerprint,
                               size_t min_prefix_tokens) {
    if (!layout.splittable()) return false;
    if (!snap.shared()) {
        size_t total_rows = 0;
        if (!snap_matches_layout(snap.local, layout, total_rows)) return false;
        snap.total_pool_rows = total_rows;
    }
    const size_t aligned = align_prefix_tokens(snap.local.tokens.size(), layout);
    if (aligned <= snap.prefix_tokens || aligned - snap.prefix_tokens < min_prefix_tokens) return false;
    promote_peer_range(snap, aligned, layout, fingerprint);
    return true;
}

size_t estimate_shared_bytes(const std::vector<int32_t>& tokens, const std::vector<const SharedSnap*>& peers,
                             const backend::SnapLayout& layout, size_t min_prefix_tokens) {
    if (!layout.splittable()) return 0;
    size_t best_p = 0;
    for (const SharedSnap* peer : peers) {
        if (!peer) continue;
        const size_t p = align_prefix_tokens(common_prefix_len(peer->local.tokens, tokens), layout);
        best_p = std::max(best_p, p);
    }
    if (best_p < min_prefix_tokens) return 0;
    return prefix_segment_bytes(best_p, layout);
}

StashAccounting compute_stash_accounting(const std::vector<const SharedSnap*>& entries,
                                         const std::vector<size_t>& extra_private_bytes, const SharedSnap* pinned) {
    StashAccounting out;
    out.stats.entries = entries.size();
    std::unordered_set<const KvSegment*> seen;
    std::unordered_set<const KvSegment*> pinned_segs;
    if (pinned) {
        for (const auto& s : pinned->segments) pinned_segs.insert(s.get());
    }
    size_t pinned_total = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const SharedSnap* e = entries[i];
        const size_t extra = i < extra_private_bytes.size() ? extra_private_bytes[i] : 0;
        const size_t priv = e->private_bytes() + extra;
        out.stats.held_bytes += priv;
        out.stats.logical_bytes += e->logical_bytes() + extra;
        if (e == pinned) pinned_total += priv;
        for (const auto& s : e->segments) {
            if (seen.insert(s.get()).second) {
                out.stats.held_bytes += s->bytes();
                if (pinned_segs.contains(s.get())) pinned_total += s->bytes();
            }
        }
    }
    out.stats.shared_segments = seen.size();
    out.stats.saved_bytes = out.stats.logical_bytes - out.stats.held_bytes;
    out.evictable_bytes = out.stats.held_bytes - pinned_total;
    return out;
}

}  // namespace tona::server
