// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/qwen4exp/seq.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "base/env.h"
#include "core/memory/kv_dynamic.h"

namespace tona::metal {

namespace {

uint64_t ch_of(const Hparams& h) { return 2 * (uint64_t)h.dn_k_dim() + h.dn_v_dim(); }

Recurrent make_recurrent(Device& dev, const Hparams& h) {
    Recurrent r;
    for (uint32_t l = 0; l < h.n_layer; l++) {
        if (h.is_qsa(l)) {
            r.raw_ring.push_back(dev.floats((uint64_t)raw_ring_slots(h) * h.idx_dim));
            continue;
        }
        r.dn_state.push_back(dev.floats((uint64_t)h.dn_v_heads * 128 * 128));
        r.dn_win.push_back(dev.floats((uint64_t)(h.dn_conv - 1) * ch_of(h)));
    }
    r.ple_ring = dev.floats((uint64_t)ple_ring_cap(h) * h.n_hc * h.d);
    return r;
}

// Every buffer of a Recurrent in one order, for copies and the stash layout
std::vector<Buf> buffers(const Recurrent& r) {
    std::vector<Buf> all(r.dn_state);
    all.insert(all.end(), r.dn_win.begin(), r.dn_win.end());
    all.push_back(r.ple_ring);
    all.insert(all.end(), r.raw_ring.begin(), r.raw_ring.end());
    return all;
}

void zero(const Buf& b) { std::memset(b.b.contents, 0, b.b.length); }

int64_t kv_step_init_env() { return env::integer("TONA_KV_STEP_INIT", backend::kDefaultKvStepInit); }

struct QsaBufs {
    Buf k, v, raw, pool;  // raw only for the MTP head's layers
};

uint64_t kv_elem_bytes(bool kv_fp16) { return kv_fp16 ? 2 : 4; }

// Bytes of one K or V buffer for cap cells, in whole floats. Slack for the prefill tiles: attend_t reads K and V in
// windows of 8 cells, idx_score_t pool rows in tiles of 32 blocks; what lies past the end is masked, but must be inside
// the buffer
uint64_t alloc_qsa_bytes(const Hparams& h, int64_t cap, bool kv_fp16) {
    const uint64_t nkv = (uint64_t)h.n_head_kv * h.head_dim;
    return (((uint64_t)cap + 8) * nkv * kv_elem_bytes(kv_fp16) + 3) / 4 * 4;
}

QsaBufs alloc_qsa_bufs(Device& dev, const Hparams& h, int64_t cap, bool kv_fp16, bool extra) {
    const uint64_t kv_floats = alloc_qsa_bytes(h, cap, kv_fp16) / 4;
    return {dev.floats(kv_floats), dev.floats(kv_floats), extra ? dev.floats(cap * h.idx_dim) : Buf{},
            dev.floats((cap / h.idx_block + 32) * h.idx_dim)};
}

void release(Device& dev, QsaBufs& b) {
    dev.release(b.k), dev.release(b.v), dev.release(b.pool);
    if (b.raw.b) dev.release(b.raw);
}

// The QSA buffers of s at index i (the MTP head's behind the layers')
QsaBufs qsa_of(const SeqState& s, size_t i) {
    const size_t n = s.idx_pool.size() - s.extra_raw.size();
    return {s.kv_k[i], s.kv_v[i], i >= n ? s.extra_raw[i - n] : Buf{}, s.idx_pool[i]};
}

void set_qsa(SeqState& s, size_t i, QsaBufs b) {
    const size_t n = s.idx_pool.size() - s.extra_raw.size();
    s.kv_k[i] = std::move(b.k), s.kv_v[i] = std::move(b.v), s.idx_pool[i] = std::move(b.pool);
    if (i >= n) s.extra_raw[i - n] = std::move(b.raw);
}

// New buffers of capacity cap for every QSA index of s; on a failed allocation none stay allocated
std::vector<QsaBufs> alloc_all(Device& dev, const SeqState& s, const Hparams& h, int64_t cap) {
    const size_t n = s.idx_pool.size() - s.extra_raw.size();
    std::vector<QsaBufs> next;
    next.reserve(s.kv_k.size());
    try {
        for (size_t i = 0; i < s.kv_k.size(); i++) next.push_back(alloc_qsa_bufs(dev, h, cap, s.kv_fp16, i >= n));
    } catch (...) {
        for (QsaBufs& b : next) release(dev, b);
        throw;
    }
    return next;
}

void copy_prefix(const Buf& src, Buf& dst, uint64_t bytes) {
    const uint64_t n = std::min<uint64_t>(bytes, std::min<uint64_t>(src.b.length, dst.b.length));
    if (n > 0) std::memcpy(dst.b.contents, src.b.contents, n);
    if (dst.b.length > n) std::memset(static_cast<uint8_t*>(dst.b.contents) + n, 0, dst.b.length - n);
}

}  // namespace

SeqState make_seq(Device& dev, const Hparams& h, int64_t max_ctx, int extra_qsa, bool kv_fp16) {
    SeqState s{make_recurrent(dev, h), make_recurrent(dev, h), make_recurrent(dev, h), {}, {}, {}, {}, {}, 0, kv_fp16};
    for (size_t i = 0; i < s.live.dn_state.size(); i++) {
        s.keep.qkv.push_back(dev.floats((uint64_t)backend::BMAX * ch_of(h)));
        s.keep.alpha.push_back(dev.floats((uint64_t)backend::BMAX * h.dn_v_heads));
        s.keep.beta.push_back(dev.floats((uint64_t)backend::BMAX * h.dn_v_heads));
    }
    s.kv_cap = backend::kv_step_init(max_ctx, kv_step_init_env());
    for (uint32_t l = 0; l < h.n_layer + (uint32_t)extra_qsa; l++) {
        if (l < h.n_layer && !h.is_qsa(l)) continue;
        QsaBufs b = alloc_qsa_bufs(dev, h, s.kv_cap, kv_fp16, l >= h.n_layer);
        s.kv_k.push_back(std::move(b.k));
        s.kv_v.push_back(std::move(b.v));
        if (l >= h.n_layer) s.extra_raw.push_back(std::move(b.raw));
        s.idx_pool.push_back(std::move(b.pool));
    }
    return s;
}

void release_seq(Device& dev, SeqState& s) {
    for (Recurrent* r : {&s.live, &s.backup, &s.saved}) {
        for (Buf& b : r->dn_state) dev.release(b);
        for (Buf& b : r->dn_win) dev.release(b);
        dev.release(r->ple_ring);
        for (Buf& b : r->raw_ring) dev.release(b);
    }
    for (auto* v : {&s.keep.qkv, &s.keep.alpha, &s.keep.beta, &s.kv_k, &s.kv_v, &s.idx_pool, &s.extra_raw})
        for (Buf& b : *v) dev.release(b);
    s = SeqState{};
}

bool ensure_seq_kv(Device& dev, SeqState& s, const Hparams& h, int64_t needed_pos, int64_t max_ctx, int64_t live_pos) {
    if (needed_pos <= s.kv_cap || s.kv_k.empty()) return false;
    const int64_t new_cap = backend::kv_next_step(s.kv_cap, needed_pos, max_ctx, kv_step_init_env());
    return grow_seq_kv(dev, s, h, new_cap, live_pos);
}

// One layer after the other: the extra peak is one layer's new buffers, not all of them
bool grow_seq_kv(Device& dev, SeqState& s, const Hparams& h, int64_t new_cap, int64_t live_pos) {
    if (new_cap <= s.kv_cap || s.kv_k.empty()) return false;
    const int64_t keep = std::clamp<int64_t>(live_pos, 0, s.kv_cap);
    const uint64_t kv_bytes = (uint64_t)keep * h.n_head_kv * h.head_dim * kv_elem_bytes(s.kv_fp16);
    const uint64_t raw_bytes = (uint64_t)keep * h.idx_dim * 4;
    const uint64_t pool_bytes = backend::snap_pool_rows(keep, h.idx_block) * h.idx_dim * 4;
    const size_t n = s.idx_pool.size() - s.extra_raw.size();
    const uint64_t k_len = alloc_qsa_bytes(h, new_cap, s.kv_fp16);
    for (size_t i = 0; i < s.kv_k.size(); i++) {
        QsaBufs old = qsa_of(s, i);
        if (old.k.b.length >= k_len) continue;  // grown by an earlier call that failed at a later layer
        QsaBufs next = alloc_qsa_bufs(dev, h, new_cap, s.kv_fp16, i >= n);
        copy_prefix(old.k, next.k, kv_bytes);
        copy_prefix(old.v, next.v, kv_bytes);
        if (old.raw.b) copy_prefix(old.raw, next.raw, raw_bytes);
        copy_prefix(old.pool, next.pool, pool_bytes);
        release(dev, old);
        set_qsa(s, i, std::move(next));
    }
    s.kv_cap = new_cap;
    return true;
}

bool shrink_seq_kv(Device& dev, SeqState& s, const Hparams& h, int64_t max_ctx) {
    const int64_t init_cap = backend::kv_step_init(max_ctx, kv_step_init_env());
    if (s.kv_cap <= init_cap || s.kv_k.empty()) return false;
    std::vector<QsaBufs> next = alloc_all(dev, s, h, init_cap);
    for (size_t i = 0; i < s.kv_k.size(); i++) {
        zero(next[i].k), zero(next[i].v), zero(next[i].pool);
        if (next[i].raw.b) zero(next[i].raw);
        QsaBufs old = qsa_of(s, i);
        release(dev, old);
        set_qsa(s, i, std::move(next[i]));
    }
    s.kv_cap = init_cap;
    return true;
}

SeqLayout seq_layout(const Hparams& h, bool kv_fp16) {
    SeqLayout l;
    uint32_t n_dn = 0;
    for (uint32_t i = 0; i < h.n_layer; i++) h.is_qsa(i) ? l.n_qsa++ : n_dn++;
    l.recurrent = n_dn * ((uint64_t)h.dn_v_heads * 128 * 128 + (uint64_t)(h.dn_conv - 1) * ch_of(h)) * 4 +
                  (uint64_t)ple_ring_cap(h) * h.n_hc * h.d * 4 + (uint64_t)l.n_qsa * raw_ring_slots(h) * h.idx_dim * 4;
    l.kv = (uint64_t)h.n_head_kv * h.head_dim * kv_elem_bytes(kv_fp16);
    l.pool = (uint64_t)h.idx_dim * 4;
    l.idx_block = h.idx_block;
    return l;
}

void clear(SeqState& s) {
    for (Recurrent* r : {&s.live, &s.backup, &s.saved}) {
        for (const Buf& b : buffers(*r)) zero(b);
        r->start = 0;
    }
    for (auto* v : {&s.kv_k, &s.kv_v, &s.extra_raw, &s.idx_pool})
        for (const Buf& b : *v) zero(b);
}

void copy(id<MTLCommandBuffer> cb, const Recurrent& from, Recurrent& to) {
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    const std::vector<Buf> a = buffers(from), b = buffers(to);
    for (size_t i = 0; i < a.size(); i++)
        [blit copyFromBuffer:a[i].b sourceOffset:0 toBuffer:b[i].b destinationOffset:0 size:a[i].b.length];
    [blit endEncoding];
    to.start = from.start;
}

void restore_after(id<MTLCommandBuffer> cb, SeqState& s, int m, int nb, uint32_t ring_cap) {
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    const auto all = [&](const std::vector<Buf>& from, const std::vector<Buf>& to) {
        for (size_t i = 0; i < from.size(); i++)
            [blit copyFromBuffer:from[i].b sourceOffset:0 toBuffer:to[i].b destinationOffset:0 size:from[i].b.length];
    };
    all(s.backup.dn_state, s.live.dn_state);
    all(s.backup.dn_win, s.live.dn_win);
    // Ring capacity is (ple_conv - 1) * ple_ngram + BMAX >= nb, so rejected slots m .. nb - 1 never alias 0 .. m - 1.
    const uint64_t slot = s.backup.ple_ring.b.length / ring_cap;
    for (int t = m; t < nb; t++) {
        const uint64_t off = (uint64_t)ple_ring_slot(s.backup.start, (uint32_t)t, ring_cap) * slot;
        [blit copyFromBuffer:s.backup.ple_ring.b
                 sourceOffset:off
                     toBuffer:s.live.ple_ring.b
            destinationOffset:off
                         size:slot];
    }
    [blit endEncoding];
    s.live.start = ple_ring_slot(s.backup.start, (uint32_t)m, ring_cap);
}

void stash_head(const SeqState& s, const SeqLayout& l, int64_t pos, backend::HostSnap& out) {
    out.state.resize(l.recurrent + 4);
    uint8_t* p = out.state.data();
    for (const Buf& b : buffers(s.saved)) {
        std::memcpy(p, b.b.contents, b.b.length);
        p += b.b.length;
    }
    std::memcpy(p, &s.saved.start, 4);
    const uint64_t poolb = l.pool_rows(pos) * l.pool;
    out.pool.resize(l.n_qsa * poolb);
    for (uint32_t i = 0; i < l.n_qsa; i++) std::memcpy(out.pool.data() + i * poolb, s.idx_pool[i].b.contents, poolb);
    out.kv.clear();
    out.dring.clear();
}

// Row `row0` of plane `plane`: plane 2i is K and 2i + 1 is V of QSA layer i, as stash() lays them out
const uint8_t* stash_kv_rows(const SeqState& s, const SeqLayout& l, size_t plane, size_t row0) {
    const Buf& b = plane % 2 == 0 ? s.kv_k[plane / 2] : s.kv_v[plane / 2];
    return static_cast<const uint8_t*>(b.b.contents) + row0 * l.kv;
}

void stash(const SeqState& s, const SeqLayout& l, int64_t pos, backend::HostSnap& out) {
    stash_head(s, l, pos, out);
    const uint64_t kvb = pos * l.kv;
    out.kv.resize(uint64_t{l.n_qsa} * 2 * kvb);
    uint8_t* k = out.kv.data();
    for (uint32_t i = 0; i < l.n_qsa; i++) {
        std::memcpy(k, s.kv_k[i].b.contents, kvb), k += kvb;
        std::memcpy(k, s.kv_v[i].b.contents, kvb), k += kvb;
    }
}

void unstash(SeqState& s, const SeqLayout& l, const backend::HostSnap& in) {
    const uint8_t* p = in.state.data();
    for (const Buf& b : buffers(s.saved)) {
        std::memcpy(b.b.contents, p, b.b.length);
        p += b.b.length;
    }
    std::memcpy(&s.saved.start, p, 4);
    const uint64_t kvb = in.pos * l.kv, poolb = l.pool_rows(in.pos) * l.pool;
    const uint8_t* k = in.kv_data();
    for (uint32_t i = 0; i < l.n_qsa; i++) {
        std::memcpy(s.kv_k[i].b.contents, k, kvb), k += kvb;
        std::memcpy(s.kv_v[i].b.contents, k, kvb), k += kvb;
        std::memcpy(s.idx_pool[i].b.contents, in.pool.data() + i * poolb, poolb);
    }
}

bool snap_fits(const SeqLayout& l, const backend::HostSnap& in, int64_t max_ctx) {
    if (!backend::snap_pos_ok(in, max_ctx)) return false;
    if (in.state.size() != l.recurrent + 4) return false;  // dring: the MTP head's part, the runner checks it
    return backend::snap_kv_pool_ok(in, in.pos * l.kv_row(), l.n_qsa * l.pool_rows(in.pos) * l.pool);
}

}  // namespace tona::metal
