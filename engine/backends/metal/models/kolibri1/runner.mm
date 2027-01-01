// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/kolibri1/runner.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/metal/kernels/params.h"
#include "base/env.h"
#include "base/nan_guard.h"
#include "core/host_logits.h"
#include "core/memory/snap_layout.h"

namespace tona::metal::kol {

namespace {

constexpr int NLL_ROWS = 64;

void finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) throw std::runtime_error(std::string("Metal: pass failed: ") + cb.error.description.UTF8String);
}

std::vector<Buf> ring_buffers(const RingState& r) {
    std::vector<Buf> all(r.slide_ring);
    all.insert(all.end(), r.raw_k0.begin(), r.raw_k0.end());
    return all;
}

void blit_rings(id<MTLCommandBuffer> cb, const RingState& from, RingState& to) {
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    const std::vector<Buf> a = ring_buffers(from), b = ring_buffers(to);
    for (size_t i = 0; i < a.size(); i++)
        [blit copyFromBuffer:a[i].b sourceOffset:0 toBuffer:b[i].b destinationOffset:0 size:a[i].b.length];
    [blit endEncoding];
}

Layout layout_of(const Kolibri1Hparams& h, const Pass& pass) {
    Layout l;
    l.pool_block = h.pool_block;
    l.kv_stride = (uint64_t)2 * h.n_head_kv * KOLIBRI_NVFP4_HEAD_BYTES;
    l.kv_format = "NVFP4";
    const uint64_t ring_b = (uint64_t)pass.rcap() * h.n_head_kv * h.head_dim * 4;
    const uint64_t raw_b = (uint64_t)pass.raw_cap() * h.head_dim * 4;
    for (uint32_t i = 0; i < h.n_layer; i++) {
        if (h.is_window[i])
            l.ring_bytes += ring_b;
        else if (h.owns_kv(i))
            l.ring_bytes += raw_b, l.n_sparse++;
    }
    return l;
}

size_t blk_pool_bytes(const Layout& l, int64_t pos) {
    return (size_t)l.n_sparse * (size_t)(pos / l.pool_block) * KOLIBRI_NVFP4_HEAD_BYTES;
}

}  // namespace

Runner::Runner(Device& dev, Weights& w, const Kolibri1Model& m, int64_t max_ctx, int seqs, int chunk)
    : dev_(dev),
      pass_(dev, w, m, max_ctx, chunk),
      layout_(layout_of(m.hp(), pass_)),
      max_ctx_(max_ctx),
      vocab_(m.hp().vocab),
      chunk_(chunk) {
    logits_ = dev.floats((uint64_t)BMAX * backend::SMAX * vocab_);
    if (env::flag("TONA_METAL_PROFILE")) {
        prof_ = std::make_unique<Profiler>(dev);
        pass_.prof_parts = true;
    }
    life_.init(seqs);
    for (int i = 0; i < seqs; i++) slots_.push_back(std::make_unique<Slot>());
    life_.set_base_bytes(alloc_slot(0));
}

size_t Runner::alloc_slot(int s) {
    const uint64_t before = dev_.allocated();
    slots_[s]->st = pass_.make_state();
    return dev_.allocated() - before;
}

void Runner::free_slot(int s) {
    State& st = slots_[s]->st;
    for (RingState* r : {&st.live, &st.saved}) {
        for (Buf& b : r->slide_ring) dev_.release(b);
        for (Buf& b : r->raw_k0) dev_.release(b);
    }
    for (Buf& b : st.kv_nvfp4) dev_.release(b);
    for (Buf& b : st.blk_sum) dev_.release(b);
    *slots_[s] = Slot{};
}

void Runner::check_idle(const char* what) const {
    if (!cur().pass.empty()) throw std::logic_error(std::string("Metal backend: ") + what + " before commit");
}

void Runner::use(int s) {
    if (s < 0 || s >= seqs()) throw std::out_of_range("Metal backend: no slot " + std::to_string(s));
    life_.ensure(s, [this](int k) { return alloc_slot(k); });
    cur_ = s;
}

bool Runner::deactivate_slot(int s) {
    bool busy = false;
    for (const auto& x : slots_) busy |= !x->pass.empty();
    if (!life_.release(s, busy, [this](int k) { free_slot(k); })) return false;
    if (cur_ == s) cur_ = 0;
    return true;
}

void Runner::profiled(State& st, const PassIn& in) {
    PassSplitGuard guard{pass_.split, [this](const char* name) { return prof_->next(name); }, &pass_.concurrent, false};
    pass_.begin(prof_->next("embed"), in);
    for (uint32_t l = 0; l < pass_.layers(); l++) pass_.layer(nil, st, in, l);
    pass_.finish(prof_->next("lm_head"), in);
    prof_->end();
}

void Runner::run(Slot& s, const int32_t* tok, int nb, const Buf& logits) {
    @autoreleasepool {
        const PassIn in{tok, nb, s.pos, logits, false, nullptr, 0};
        if (prof_) {
            profiled(s.st, in);
        } else {
            id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            ComputeEncoderGuard enc_guard{enc, &pass_.concurrent, true};
            pass_.begin(enc, in);
            for (uint32_t l = 0; l < pass_.layers(); l++) pass_.layer(enc, s.st, in, l);
            pass_.finish(enc, in);
            enc_guard.end();
            finish(cb);
        }
    }
    const uint32_t n = pass_.router_nans();
    nans_ += n;
    nan::report("router logits", n, "position " + std::to_string(s.pos));
}

void Runner::run_batch(const int* slots, const int* n, int k, const int32_t* tok) {
    BatchSlot batch[backend::SMAX];
    int total = 0;
    for (int i = 0; i < k; i++) {
        Slot& s = *slots_[slots[i]];
        batch[i] = {&s.st, s.pos, total, n[i]};
        total += n[i];
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        ComputeEncoderGuard enc_guard{enc, &pass_.concurrent, true};
        const PassIn in{tok, total, 0, logits_, false, batch, k};
        pass_.begin(enc, in);
        for (uint32_t l = 0; l < pass_.layers(); l++) pass_.layer(enc, *batch[0].st, in, l);
        pass_.finish(enc, in);
        enc_guard.end();
        finish(cb);
    }
    for (int i = 0; i < k; i++) slots_[slots[i]]->pass.assign(tok + batch[i].row0, tok + batch[i].row0 + n[i]);
    const uint32_t nr = pass_.router_nans();
    nans_ += nr;
    nan::report("router logits", nr, "position " + std::to_string(batch[0].pos));
}

const float* Runner::forward(const int* slots, const int* n, int k, const int32_t* tok) {
    dev_.touch();
    if (k < 1 || k > seqs()) throw std::logic_error("Metal backend: forward over no or too many slots");
    int total = 0;
    for (int i = 0; i < k; i++) {
        if (!life_.active(slots[i])) throw std::logic_error("Metal backend: forward on a slot without storage");
        if (!at(slots[i]).pass.empty()) throw std::logic_error("Metal backend: forward without commit");
        if (n[i] < 1 || n[i] > BMAX) throw std::logic_error("Metal backend: pass width outside 1..8");
        total += n[i];
    }
    if (batch_multi_ && k > 1 && total <= BMAX) {
        run_batch(slots, n, k, tok);
        return logits_.f32();
    }
    uint64_t row = 0;
    for (int i = 0; i < k; i++) {
        Slot& s = *slots_[slots[i]];
        run(s, tok, n[i], logits_.at(row * vocab_ * 4));
        s.pass.assign(tok, tok + n[i]);
        tok += n[i], row += n[i];
    }
    return logits_.f32();
}

// Rings have +BMAX slack (rcap = window + BMAX, raw_cap = pool_block + BMAX), so uncommitted tokens never overwrite
// entries needed after commit(m < nb).
void Runner::commit(int m) {
    Slot& s = cur();
    const int nb = (int)s.pass.size();
    if (m < 1 || m > nb) throw std::logic_error("Metal backend: commit outside 1..nb of the pass");
    s.tokens.insert(s.tokens.end(), s.pass.begin(), s.pass.begin() + m);
    s.pos += m;
    s.pass.clear();
}

void Runner::by_layer(State& st, const PassIn& in) {
    std::vector<id<MTLCommandBuffer>> cbs;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    {
        ComputeEncoderGuard enc_guard{enc};
        PassSplitGuard guard{pass_.split,
                             [&](const char*) {
                                 enc_guard.end();
                                 [cb commit];
                                 cbs.push_back(cb);
                                 cb = [dev_.queue() commandBuffer];
                                 return enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                             },
                             &pass_.concurrent, true};
        const uint32_t layers = pass_.layers();
        for (uint32_t part = 0; part < layers + 2; part++) {
            cb = [dev_.queue() commandBuffer];
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (part == 0)
                pass_.begin(enc, in);
            else if (part <= layers)
                pass_.layer(enc, st, in, part - 1);
            else
                pass_.finish(enc, in);
            enc_guard.end();
            [cb commit];
            cbs.push_back(cb);
        }
    }
    for (id<MTLCommandBuffer> c : cbs) {
        [c waitUntilCompleted];
        if (c.error) throw std::runtime_error(std::string("Metal: prefill failed: ") + c.error.description.UTF8String);
    }
}

void Runner::nll_of(const int32_t* next, int t0, int n, float* out) {
    if (!head_.b) head_ = dev_.floats((uint64_t)NLL_ROWS * vocab_);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ComputeEncoderGuard enc_guard{enc};
        pass_.head(enc, t0, n, head_);
        enc_guard.end();
        finish(cb);
    }
    for (int t = 0; t < n; t++) out[t] = (float)backend::neg_log_p(head_.f32() + (size_t)t * vocab_, vocab_, next[t]);
}

void Runner::prefill_chunk(Slot& s, const int32_t* tok, int nb, std::vector<float>* nll, size_t at, int64_t total) {
    @autoreleasepool {
        const PassIn in{tok, nb, s.pos, Buf{}, true};
        if (prof_)
            profiled(s.st, in);
        else
            by_layer(s.st, in);
    }
    const uint32_t n = pass_.router_nans();
    nans_ += n;
    nan::report("router logits", n, "position " + std::to_string(s.pos));
    s.tokens.insert(s.tokens.end(), tok, tok + nb);
    s.pos += nb;
    for (int t0 = 0; nll && t0 < nb && (int64_t)at + t0 + 1 < total; t0 += NLL_ROWS) {
        const int k = (int)std::min<int64_t>({NLL_ROWS, nb - t0, total - 1 - (int64_t)at - t0});
        nll_of(tok + t0 + 1, t0, k, nll->data() + at + t0);
    }
}

void Runner::prefill(const int32_t* tok, int n, std::vector<float>* nll) {
    check_idle("prefill");
    dev_.touch();
    if (nll) nll->assign(n > 1 ? n - 1 : 0, 0.0f);
    Slot& s = cur();
    for (int at = 0; at < n; at += chunk_) {
        if (aborted()) throw backend::PrefillAborted();  // between chunks nothing is in flight
        prefill_chunk(s, tok + at, std::min(chunk_, n - at), nll, at, n);
    }
}

void Runner::copy_rings(const RingState& from, RingState& to) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        blit_rings(cb, from, to);
        finish(cb);
    }
}

void Runner::reset() {
    Slot& s = cur();
    for (RingState* r : {&s.st.live, &s.st.saved})
        for (const Buf& b : ring_buffers(*r)) std::memset(b.b.contents, 0, b.b.length);
    s.tokens.clear(), s.pass.clear(), s.snap_tokens.clear();
    s.pos = s.snap_pos = 0;
    s.snap = false;
}

void Runner::save_state() {
    check_idle("save_state");
    Slot& s = cur();
    copy_rings(s.st.live, s.st.saved);
    s.snap_pos = s.pos, s.snap_tokens = s.tokens, s.snap = true;
}

void Runner::load_state() {
    Slot& s = cur();
    if (!s.snap || !s.pass.empty())
        throw std::runtime_error("Metal backend: load_state without a save point or before commit");
    copy_rings(s.st.saved, s.st.live);
    s.pos = s.snap_pos, s.tokens = s.snap_tokens;
}

void Runner::stash(backend::HostSnap& out) const {
    stash_head(out);
    const size_t kvb = (size_t)out.pos * layout_.kv_stride;
    out.kv.resize((size_t)layout_.n_sparse * kvb);
    uint8_t* k = out.kv.data();
    for (uint32_t i = 0; i < layout_.n_sparse; i++) std::memcpy(k, stash_kv_rows(i, 0), kvb), k += kvb;
}

// One plane per sparse layer (its NVFP4 K and V of a position, kv_stride bytes), in the order stash() copies them
std::vector<size_t> Runner::stash_plane_bytes() const {
    return std::vector<size_t>(layout_.n_sparse, layout_.kv_stride);
}

// What stash() fills except the KV rows: the sliding-window rings, the block sums of the sparse layers and the tokens
void Runner::stash_head(backend::HostSnap& out) const {
    const Slot& s = cur();
    if (!s.snap) throw std::runtime_error("Metal backend: stash without a save point");
    out.kv.clear();
    out.state.resize(layout_.ring_bytes + 4);
    uint8_t* p = out.state.data();
    for (const Buf& b : ring_buffers(s.st.saved)) std::memcpy(p, b.b.contents, b.b.length), p += b.b.length;
    std::memset(p, 0, 4);
    const size_t blkb = (size_t)(s.snap_pos / layout_.pool_block) * KOLIBRI_NVFP4_HEAD_BYTES;
    out.pool.resize((size_t)layout_.n_sparse * blkb);
    uint8_t* pb = out.pool.data();
    for (uint32_t i = 0; i < layout_.n_sparse; i++) std::memcpy(pb, s.st.blk_sum[i].b.contents, blkb), pb += blkb;
    out.tokens = s.snap_tokens, out.pos = s.snap_pos, out.commit = 0, out.parity = 0;
}

// Row `row0` of a plane in place (shared memory): the rows of a sparse layer are the prefix of its buffer
const uint8_t* Runner::stash_kv_rows(size_t plane, size_t row0) const {
    return static_cast<const uint8_t*>(cur().st.kv_nvfp4[plane].b.contents) + row0 * layout_.kv_stride;
}

size_t Runner::stash_bytes() const {
    const Slot& s = cur();
    if (!s.snap) return 0;
    return backend::snap_total_bytes(layout_.ring_bytes + 4, (size_t)s.snap_pos * layout_.kv_row(),
                                     blk_pool_bytes(layout_, s.snap_pos));
}

bool Runner::snap_fits(const backend::HostSnap& in) const {
    return in.commit == 0 && in.parity == 0 && backend::snap_pos_ok(in, max_ctx_) &&
           in.state.size() == layout_.ring_bytes + 4 && in.kv.size() == (size_t)in.pos * layout_.kv_row() &&
           in.pool.size() == blk_pool_bytes(layout_, in.pos);
}

void Runner::unstash(const backend::HostSnap& in) {
    check_idle("unstash");
    if (!snap_fits(in)) throw std::runtime_error("Metal backend: stash of another layout");
    Slot& s = cur();
    const uint8_t* p = in.state.data();
    for (const Buf& b : ring_buffers(s.st.saved)) std::memcpy(b.b.contents, p, b.b.length), p += b.b.length;
    const size_t kvb = (size_t)in.pos * layout_.kv_stride;
    const uint8_t* k = in.kv.data();
    for (uint32_t i = 0; i < layout_.n_sparse; i++) std::memcpy(s.st.kv_nvfp4[i].b.contents, k, kvb), k += kvb;
    const size_t blkb = (size_t)(in.pos / layout_.pool_block) * KOLIBRI_NVFP4_HEAD_BYTES;
    const uint8_t* pb = in.pool.data();
    for (uint32_t i = 0; i < layout_.n_sparse; i++) std::memcpy(s.st.blk_sum[i].b.contents, pb, blkb), pb += blkb;
    s.snap_tokens = in.tokens, s.snap_pos = in.pos, s.snap = true;
    load_state();
}

}  // namespace tona::metal::kol
