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
        if (h.is_qsa(l)) continue;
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
    return all;
}

void zero(const Buf& b) { std::memset(b.b.contents, 0, b.b.length); }

int64_t kv_step_init_env() { return env::integer("TONA_KV_STEP_INIT", backend::kDefaultKvStepInit); }

struct QsaBufs {
    Buf k, v, raw, pool;
};

QsaBufs alloc_qsa_bufs(Device& dev, const Hparams& h, int64_t cap) {
    const uint64_t nkv = (uint64_t)h.n_head_kv * h.head_dim;
    // Slack for the prefill tiles: attend_t reads K and V in windows of 8 cells, idx_score_t pool rows in tiles of
    // 32 blocks; what lies past the end is masked, but must be inside the buffer
    return {dev.floats((cap + 8) * nkv), dev.floats((cap + 8) * nkv), dev.floats(cap * h.idx_dim),
            dev.floats((cap / h.idx_block + 32) * h.idx_dim)};
}

void copy_prefix(const Buf& src, Buf& dst, uint64_t bytes) {
    const uint64_t n = std::min<uint64_t>(bytes, std::min<uint64_t>(src.b.length, dst.b.length));
    if (n > 0) std::memcpy(dst.b.contents, src.b.contents, n);
    if (dst.b.length > n) std::memset(static_cast<uint8_t*>(dst.b.contents) + n, 0, dst.b.length - n);
}

}  // namespace

SeqState make_seq(Device& dev, const Hparams& h, int64_t max_ctx, int extra_qsa) {
    SeqState s{make_recurrent(dev, h), make_recurrent(dev, h), make_recurrent(dev, h), {}, {}, {}, {}, {}, 0};
    for (size_t i = 0; i < s.live.dn_state.size(); i++) {
        s.keep.qkv.push_back(dev.floats((uint64_t)backend::BMAX * ch_of(h)));
        s.keep.alpha.push_back(dev.floats((uint64_t)backend::BMAX * h.dn_v_heads));
        s.keep.beta.push_back(dev.floats((uint64_t)backend::BMAX * h.dn_v_heads));
    }
    s.kv_cap = backend::kv_step_init(max_ctx, kv_step_init_env());
    for (uint32_t l = 0; l < h.n_layer + (uint32_t)extra_qsa; l++) {
        if (l < h.n_layer && !h.is_qsa(l)) continue;
        QsaBufs b = alloc_qsa_bufs(dev, h, s.kv_cap);
        s.kv_k.push_back(std::move(b.k));
        s.kv_v.push_back(std::move(b.v));
        s.idx_raw.push_back(std::move(b.raw));
        s.idx_pool.push_back(std::move(b.pool));
    }
    return s;
}

bool ensure_seq_kv(Device& dev, SeqState& s, const Hparams& h, int64_t needed_pos, int64_t max_ctx, int64_t live_pos) {
    if (needed_pos <= s.kv_cap || s.kv_k.empty()) return false;
    const int64_t new_cap = backend::kv_next_step(s.kv_cap, needed_pos, max_ctx, kv_step_init_env());
    if (new_cap <= s.kv_cap) return false;
    const int64_t keep = std::clamp<int64_t>(live_pos, 0, s.kv_cap);
    const uint64_t kv_bytes = (uint64_t)keep * h.n_head_kv * h.head_dim * 4;
    const uint64_t raw_bytes = (uint64_t)keep * h.idx_dim * 4;
    const uint64_t pool_bytes = backend::snap_pool_rows(keep, h.idx_block) * h.idx_dim * 4;
    std::vector<QsaBufs> next;
    next.reserve(s.kv_k.size());
    try {
        for (size_t i = 0; i < s.kv_k.size(); i++) next.push_back(alloc_qsa_bufs(dev, h, new_cap));
    } catch (...) {
        for (QsaBufs& b : next) dev.release(b.k), dev.release(b.v), dev.release(b.raw), dev.release(b.pool);
        throw;
    }
    for (size_t i = 0; i < s.kv_k.size(); i++) {
        copy_prefix(s.kv_k[i], next[i].k, kv_bytes);
        copy_prefix(s.kv_v[i], next[i].v, kv_bytes);
        copy_prefix(s.idx_raw[i], next[i].raw, raw_bytes);
        copy_prefix(s.idx_pool[i], next[i].pool, pool_bytes);
    }
    for (size_t i = 0; i < s.kv_k.size(); i++) {
        dev.release(s.kv_k[i]), dev.release(s.kv_v[i]), dev.release(s.idx_raw[i]), dev.release(s.idx_pool[i]);
        s.kv_k[i] = std::move(next[i].k);
        s.kv_v[i] = std::move(next[i].v);
        s.idx_raw[i] = std::move(next[i].raw);
        s.idx_pool[i] = std::move(next[i].pool);
    }
    s.kv_cap = new_cap;
    return true;
}

bool shrink_seq_kv(Device& dev, SeqState& s, const Hparams& h, int64_t max_ctx) {
    const int64_t init_cap = backend::kv_step_init(max_ctx, kv_step_init_env());
    if (s.kv_cap <= init_cap || s.kv_k.empty()) return false;
    std::vector<QsaBufs> next;
    next.reserve(s.kv_k.size());
    try {
        for (size_t i = 0; i < s.kv_k.size(); i++) next.push_back(alloc_qsa_bufs(dev, h, init_cap));
    } catch (...) {
        for (QsaBufs& b : next) dev.release(b.k), dev.release(b.v), dev.release(b.raw), dev.release(b.pool);
        throw;
    }
    for (size_t i = 0; i < s.kv_k.size(); i++) {
        zero(next[i].k), zero(next[i].v), zero(next[i].raw), zero(next[i].pool);
        dev.release(s.kv_k[i]), dev.release(s.kv_v[i]), dev.release(s.idx_raw[i]), dev.release(s.idx_pool[i]);
        s.kv_k[i] = std::move(next[i].k);
        s.kv_v[i] = std::move(next[i].v);
        s.idx_raw[i] = std::move(next[i].raw);
        s.idx_pool[i] = std::move(next[i].pool);
    }
    s.kv_cap = init_cap;
    return true;
}

SeqLayout seq_layout(const Hparams& h) {
    SeqLayout l;
    uint32_t n_dn = 0;
    for (uint32_t i = 0; i < h.n_layer; i++) h.is_qsa(i) ? l.n_qsa++ : n_dn++;
    l.recurrent = n_dn * ((uint64_t)h.dn_v_heads * 128 * 128 + (uint64_t)(h.dn_conv - 1) * ch_of(h)) * 4 +
                  (uint64_t)ple_ring_cap(h) * h.n_hc * h.d * 4;
    l.kv = (uint64_t)h.n_head_kv * h.head_dim * 4;
    l.raw = (uint64_t)h.idx_dim * 4;
    l.pool = (uint64_t)h.idx_dim * 4;
    l.idx_block = h.idx_block;
    return l;
}

void clear(SeqState& s) {
    for (Recurrent* r : {&s.live, &s.backup, &s.saved}) {
        for (const Buf& b : buffers(*r)) zero(b);
        r->start = 0;
    }
    for (auto* v : {&s.kv_k, &s.kv_v, &s.idx_raw, &s.idx_pool})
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

void stash(const SeqState& s, const SeqLayout& l, int64_t pos, backend::HostSnap& out) {
    out.state.resize(l.recurrent + 4);
    uint8_t* p = out.state.data();
    for (const Buf& b : buffers(s.saved)) {
        std::memcpy(p, b.b.contents, b.b.length);
        p += b.b.length;
    }
    std::memcpy(p, &s.saved.start, 4);
    const uint64_t kvb = pos * l.kv, rawb = pos * l.raw, poolb = l.pool_rows(pos) * l.pool;
    out.kv.resize(l.n_qsa * (2 * kvb + rawb));
    out.pool.resize(l.n_qsa * poolb);
    uint8_t* k = out.kv.data();
    for (uint32_t i = 0; i < l.n_qsa; i++) {
        std::memcpy(k, s.kv_k[i].b.contents, kvb), k += kvb;
        std::memcpy(k, s.kv_v[i].b.contents, kvb), k += kvb;
        std::memcpy(k, s.idx_raw[i].b.contents, rawb), k += rawb;
        std::memcpy(out.pool.data() + i * poolb, s.idx_pool[i].b.contents, poolb);
    }
    out.dring.clear();
}

void unstash(SeqState& s, const SeqLayout& l, const backend::HostSnap& in) {
    const uint8_t* p = in.state.data();
    for (const Buf& b : buffers(s.saved)) {
        std::memcpy(b.b.contents, p, b.b.length);
        p += b.b.length;
    }
    std::memcpy(&s.saved.start, p, 4);
    const uint64_t kvb = in.pos * l.kv, rawb = in.pos * l.raw, poolb = l.pool_rows(in.pos) * l.pool;
    const uint8_t* k = in.kv.data();
    for (uint32_t i = 0; i < l.n_qsa; i++) {
        std::memcpy(s.kv_k[i].b.contents, k, kvb), k += kvb;
        std::memcpy(s.kv_v[i].b.contents, k, kvb), k += kvb;
        std::memcpy(s.idx_raw[i].b.contents, k, rawb), k += rawb;
        std::memcpy(s.idx_pool[i].b.contents, in.pool.data() + i * poolb, poolb);
    }
}

bool snap_fits(const SeqLayout& l, const backend::HostSnap& in, int64_t max_ctx) {
    if (!backend::snap_pos_ok(in, max_ctx)) return false;
    if (in.state.size() != l.recurrent + 4 || !in.dring.empty()) return false;
    return backend::snap_kv_pool_ok(in, in.pos * l.kv_row(), l.n_qsa * l.pool_rows(in.pos) * l.pool);
}

}  // namespace tona::metal
