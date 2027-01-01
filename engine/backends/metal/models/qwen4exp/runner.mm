// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/qwen4exp/runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "base/env.h"
#include "base/nan_guard.h"
#include "core/memory/budget.h"
#include "core/memory/kv_dynamic.h"
#include "core/memory/snap_layout.h"

namespace tona::metal {

namespace {

void check_cb(id<MTLCommandBuffer> cb, const char* what = "pass") {
    if (cb.error)
        throw std::runtime_error(std::string("Metal: ") + what + " failed: " + cb.error.description.UTF8String);
}

void finish(id<MTLCommandBuffer> cb) { [cb commit], [cb waitUntilCompleted], check_cb(cb); }

}  // namespace

Runner::Runner(Device& dev, Weights& w, const Qwen4ExpModel& m, const RunnerOptions& o)
    : dev_(dev),
      pass_(dev, w, m, o.mtp, o.max_ctx, o.chunk),
      layout_(seq_layout(m.hp(), pass_.kv_fp16())),
      max_ctx_(o.max_ctx),
      vocab_(m.hp().vocab),
      chunk_(o.chunk),
      m_(m),
      arena_(w.arena()) {
    logits_ = dev.floats((uint64_t)BMAX * backend::SMAX * vocab_);
    if (o.mtp) {
        mvocab_ = std::make_unique<MtpVocab>(dev, m);
        auto& mb = pass_.mtp_bufs();
        mb.head = mvocab_->head(), mb.logits = dev.floats(mvocab_->rows());
        if (gpu_pick_) {
            mb.rows = mvocab_->row_tokens(), mb.pick_part = dev.floats(4ULL * 256);
            mb.pick_out = dev.floats(4), mb.pick_done = dev.floats(1);
        }
        if (const char* f = env::text("TONA_MTP_ROUTE_STATS")) {
            route_log_ = std::fopen(f, "a");
            if (!route_log_) throw std::runtime_error(std::string("Metal: cannot open ") + f);
        }
    }
    if (env::flag("TONA_METAL_PROFILE")) {
        if (arena_) throw std::runtime_error("Metal: TONA_METAL_PROFILE does not work with the arena yet");
        prof_ = std::make_unique<Profiler>(dev);
        pass_.split = [this](const char* name) { return prof_->next(name); };
    }
    life_.init(o.seqs);
    for (int i = 0; i < o.seqs; i++) slots_.push_back(std::make_unique<Slot>());
    life_.set_base_bytes(alloc_slot(0));
}

size_t Runner::alloc_slot(int s) {
    const uint64_t before = dev_.allocated();
    slots_[s]->st = make_seq(dev_, m_.hp(), max_ctx_, has_mtp() ? 1 : 0, pass_.kv_fp16());
    return dev_.allocated() - before;
}

void Runner::free_slot(int s) {
    release_seq(dev_, slots_[s]->st);
    if (fw_.s == slots_[s].get()) fw_ = {};
    *slots_[s] = Slot{};
}

Runner::~Runner() {
    if (route_log_) std::fclose(route_log_);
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

// A whole pass with every part in its own command buffer (Pass::split); layer() and finish() switch to their first
// part's encoder before they dispatch anything
void Runner::profiled(SeqState& st, const PassIn& in) {
    pass_.begin(prof_->next("embed"), in);
    for (uint32_t l = 0; l < pass_.layers(); l++) pass_.layer(nil, st, in, l);
    pass_.finish(nil, st, in);
    prof_->end();
}

void Runner::finish_timed(id<MTLCommandBuffer> cb, double prepared, const char* what) {
    [cb commit];
    const double committed = GpuGaps::enabled() ? GpuGaps::now() : 0;
    [cb waitUntilCompleted];
    check_cb(cb, what);
    if (GpuGaps::enabled())
        gaps_.add({prepared, committed, cb.GPUStartTime, cb.GPUEndTime, GpuGaps::now(), parts_, 0, 0});
    parts_ = {};
}

void Runner::save_hpass(Slot& s, int nb, int row0) {
    if (!hpass_per_slot_ || !has_mtp()) return;
    const uint64_t hcd = (uint64_t)m_.hp().n_hc * m_.hp().d;
    const float* R = pass_.residual().f32() + (uint64_t)row0 * hcd;
    s.hpass.assign(R, R + (uint64_t)nb * hcd);
    s.hpass_pos = s.pos, s.hpass_n = nb;
}

void Runner::dispatch_pass(Slot& s, id<MTLCommandBuffer> cb, const PassIn& in, double prepared) {
    if (prof_) return finish(cb), profiled(s.st, in);
    if (arena_) return run_cold(s, cb, in);
    if (split_every_ > 0) return run_groups(s, cb, in);
    if (early_commit_ > 0 && early_commit_ < (int)pass_.layers()) return run_split(s, cb, in, prepared);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    ComputeEncoderGuard enc_guard{enc};
    pass_.encode(enc, s.st, in);
    enc_guard.end();
    parts_.rows = pass_.rows_s(), parts_.positions = pass_.positions_s();
    finish_timed(cb, prepared, "pass");
}

void Runner::run(Slot& s, const int32_t* tok, int nb, const Buf& logits, bool backup) {
    ensure_slot_kv(s, s.pos + nb);
    const double prepared = GpuGaps::enabled() ? GpuGaps::now() : 0;
    fw_ = {&s, s.pos, nb};
    std::vector<int32_t> history(s.tokens);
    history.insert(history.end(), tok, tok + nb);
    if (GpuGaps::enabled()) parts_.history = GpuGaps::now() - prepared;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        if (backup) copy(cb, s.st.live, s.st.backup);
        PassIn in{tok, nb, s.pos, &history, logits};
        in.rope_delta = s.rope_delta;
        dispatch_pass(s, cb, in, prepared);
    }
    save_hpass(s, nb);
    note_nans("router logits", s.pos);
}

void Runner::run_batch(const int* slots, const int* n, int k, const int32_t* tok, bool backup) {
    const double prepared = GpuGaps::enabled() ? GpuGaps::now() : 0;
    std::vector<int32_t> hist[backend::SMAX];
    BatchSlot batch[backend::SMAX];
    int total = 0;
    for (int i = 0; i < k; i++) {
        Slot& s = *slots_[slots[i]];
        ensure_slot_kv(s, s.pos + n[i]);
        hist[i] = s.tokens;
        hist[i].insert(hist[i].end(), tok + total, tok + total + n[i]);
        batch[i] = {&s.st, s.pos, total, n[i], &hist[i], s.rope_delta};
        total += n[i];
    }
    if (GpuGaps::enabled()) parts_.history = GpuGaps::now() - prepared;
    fw_ = {slots_[slots[0]].get(), batch[0].pos, n[0]};
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        for (int i = 0; i < k; i++)
            if (backup && n[i] > 1) copy(cb, batch[i].st->live, batch[i].st->backup);
        dispatch_pass(*slots_[slots[0]], cb, {tok, total, 0, nullptr, logits_, false, false, batch, k}, prepared);
    }
    for (int i = 0; i < k; i++) {
        Slot& s = *slots_[slots[i]];
        save_hpass(s, n[i], batch[i].row0);
        s.pass.assign(tok + batch[i].row0, tok + batch[i].row0 + n[i]);
    }
    note_nans("router logits", batch[0].pos);
}

// Probe TONA_METAL_SPLIT_EVERY=n: a command buffer per n layers, each binding only the weights of its layers, for a
// model whose weights exceed one command buffer's working set (the Coder on 32 GB: 29.6 GB against 26.8,
// research/measurements/2026-11-15-mac-coder-baseline.md); with TONA_METAL_SPLIT_WAIT=1 each is waited on before the
// next is committed. The same kernels in the same order: bit-identical.
void Runner::run_groups(Slot& s, id<MTLCommandBuffer> first, const PassIn& in) {
    const auto n = (uint32_t)split_every_, layers = pass_.layers();
    std::vector<id<MTLCommandBuffer>> cbs;
    CbDrainGuard drain;
    for (uint32_t l0 = 0; l0 < layers; l0 += n) {
        id<MTLCommandBuffer> cb = cbs.empty() ? first : [dev_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ComputeEncoderGuard enc_guard{enc};
        if (l0 == 0) pass_.begin(enc, in);
        for (uint32_t l = l0; l < std::min(layers, l0 + n); l++) pass_.layer(enc, s.st, in, l);
        if (l0 + n >= layers) pass_.finish(enc, s.st, in);
        enc_guard.end();
        [cb commit], drain.track(cb);
        if (split_wait_) [cb waitUntilCompleted], drain.disarm();
        cbs.push_back(cb);
    }
    parts_.rows = pass_.rows_s(), parts_.positions = pass_.positions_s();
    drain.drain();
    for (id<MTLCommandBuffer> cb : cbs) check_cb(cb);
}

// TONA_METAL_EARLY_COMMIT=k: the inputs and the first k layers go to the GPU at once, the rest is encoded while they
// run (encoding a target pass costs about 0.8 ms of host time, research/measurements/2026-11-14-mac-gpu-gaps.md; as
// llama.cpp's n_main, ggml-metal-context.m). The same kernels in the same order on the same queue: bit-identical.
void Runner::run_split(Slot& s, id<MTLCommandBuffer> first, const PassIn& in, double prepared) {
    const auto k = (uint32_t)early_commit_;
    CbDrainGuard drain;
    id<MTLComputeCommandEncoder> enc = [first computeCommandEncoder];
    ComputeEncoderGuard enc_guard{enc};
    pass_.begin(enc, in);
    for (uint32_t l = 0; l < k; l++) pass_.layer(enc, s.st, in, l);
    enc_guard.end();
    [first commit], drain.track(first);
    const double committed = GpuGaps::enabled() ? GpuGaps::now() : 0;
    parts_.rows = pass_.rows_s(), parts_.positions = pass_.positions_s();
    id<MTLCommandBuffer> rest = [dev_.queue() commandBuffer];
    enc = [rest computeCommandEncoder];
    for (uint32_t l = k; l < pass_.layers(); l++) pass_.layer(enc, s.st, in, l);
    pass_.finish(enc, s.st, in);
    enc_guard.end();
    [rest commit], drain.track(rest);
    const double rest_committed = GpuGaps::enabled() ? GpuGaps::now() : 0;
    drain.drain();
    [first waitUntilCompleted];
    for (id<MTLCommandBuffer> cb : {first, rest}) check_cb(cb);
    if (!GpuGaps::enabled()) return;
    const double inner = std::max(0.0, rest.GPUStartTime - first.GPUEndTime);
    gaps_.add({prepared, committed, first.GPUStartTime, rest.GPUEndTime, GpuGaps::now(), parts_, inner,
               std::clamp(rest_committed - first.GPUEndTime, 0.0, inner)});
    parts_ = {};
}

const float* Runner::forward(const int* slots, const int* n, int k, const int32_t* tok, bool backup) {
    const GpuGaps::Scope scope(gaps_, GpuGaps::kTarget);
    const Arena::PassScope arena_pass(arena_);  // until the pass's command buffers completed
    dev_.touch();
    if (k < 1 || k > seqs()) throw std::logic_error("Metal backend: forward over no or too many slots");
    int total = 0;
    for (int i = 0; i < k; i++) {
        if (!life_.active(slots[i])) throw std::logic_error("Metal backend: forward on a slot without storage");
        const Slot& s = at(slots[i]);
        if (!s.pass.empty()) throw std::logic_error("Metal backend: forward without commit");
        if (n[i] < 1 || n[i] > BMAX) throw std::logic_error("Metal backend: pass width outside 1..8");
        total += n[i];
    }
    if (batch_multi_ && k > 1 && total <= BMAX) {
        run_batch(slots, n, k, tok, backup);
        return logits_.f32();
    }
    uint64_t row = 0;
    for (int i = 0; i < k; i++) {
        Slot& s = *slots_[slots[i]];
        run(s, tok, n[i], logits_.at(row * vocab_ * 4), backup && n[i] > 1);
        s.pass.assign(tok, tok + n[i]);
        tok += n[i], row += n[i];
    }
    return logits_.f32();
}

void Runner::commit(int m) {
    const GpuGaps::Scope scope(gaps_, GpuGaps::kCommit);
    Slot& s = cur();
    const int nb = (int)s.pass.size();
    if (m < 1 || m > nb) throw std::logic_error("Metal backend: commit outside 1..nb of the pass");
    // m < nb: the state from the backup and the DeltaNet recurrence of the m tokens from the inputs the pass kept, as
    // the reference does (Mega::commit, k_dn_recur); the projections' bits do not depend on the width, so this equals a
    // pass of m tokens. KV cache and indexer rows behind the new position are never read.
    if (m < nb) {
        @autoreleasepool {
            const double prepared = GpuGaps::enabled() ? GpuGaps::now() : 0;
            id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
            restore_after(cb, s.st, m, nb, ple_ring_cap(m_.hp()));
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ComputeEncoderGuard enc_guard{enc};
            pass_.replay_dn(enc, s.st, m);
            enc_guard.end();
            finish_timed(cb, prepared, "commit");
        }
        if (fw_.s == &s) fw_.n = m;
        if (s.hpass_n > 0) s.hpass_n = m;
    }
    s.tokens.insert(s.tokens.end(), s.pass.begin(), s.pass.begin() + m);
    s.pos += m;
    s.pass.clear();
}

void Runner::reset() {
    gaps_.cut();
    Slot& s = cur();
    clear(s.st);
    shrink_seq_kv(dev_, s.st, m_.hp(), max_ctx_);
    s.tokens.clear(), s.pass.clear(), s.snap_tokens.clear();
    s.pos = s.snap_pos = 0, s.rope_delta = s.snap_rope_delta = 0, s.snap = false, nan_reported_ = false;
    s.mtp.on_reset(), s.mtp.nb = 0, fw_.n = 0, s.hpass_n = 0;
}

void Runner::note_nans(const char* site, int64_t pos) {
    const uint64_t n = pass_.router_nans();
    nans_ += n;
    if (nan::report(site, n, "position " + std::to_string(pos))) nan_reported_ = true;
}

void Runner::blit(const Recurrent& from, Recurrent& to) {
    gaps_.cut();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        copy(cb, from, to);
        finish(cb);
    }
}

// The save point keeps only the recurrent part: KV rows, raw keys and pool rows before the position are never written
// again by later passes (a block's pool row is written when the block completes, always at or after the save point)
void Runner::save_state() {
    check_idle("save_state");
    Slot& s = cur();
    blit(s.st.live, s.st.saved);
    s.snap_pos = s.pos, s.snap_tokens = s.tokens, s.snap_rope_delta = s.rope_delta, s.snap = true;
    // The head's rows below its `valid` are not written again either (mtp_stash.h)
    if (!has_mtp()) return;
    s.mtp.on_save();
    const bool h = s.mtp.snap_hlast_pos >= 0 && s.mtp.snap_hlast_pos < s.pos && s.hlast.size() == mtp_hlast_floats();
    s.snap_mtp = {std::min(s.mtp.snap_valid, s.pos), h ? s.mtp.snap_hlast_pos : -1, h ? s.hlast : std::vector<float>{}};
}

void Runner::load_state() {
    Slot& s = cur();
    if (!s.snap || !s.pass.empty())
        throw std::runtime_error("Metal backend: load_state without a save point or before commit");
    blit(s.st.saved, s.st.live);
    s.pos = s.snap_pos, s.tokens = s.snap_tokens, s.rope_delta = s.snap_rope_delta;
    s.mtp.valid = std::min(s.mtp.valid, s.pos), s.mtp.nb = 0, s.mtp.scan = 0, fw_.n = 0, s.hpass_n = 0;
}

void Runner::stash(backend::HostSnap& out) const {
    const Slot& s = cur();
    if (!s.snap) throw std::runtime_error("Metal backend: stash without a save point");
    metal::stash(s.st, layout_, s.snap_pos, out);
    if (has_mtp()) mtp_stash_write(out.dring, s.snap_pos, s.snap_mtp, mtp_hlast_floats(), mtp_planes(s, s.snap_pos));
    out.tokens = s.snap_tokens, out.pos = s.snap_pos, out.commit = 0, out.parity = 0,
    out.rope_delta = s.snap_rope_delta;
}

void Runner::stash_head(backend::HostSnap& out) const {
    const Slot& s = cur();
    if (!s.snap) throw std::runtime_error("Metal backend: stash without a save point");
    metal::stash_head(s.st, layout_, s.snap_pos, out);
    if (has_mtp()) mtp_stash_write(out.dring, s.snap_pos, s.snap_mtp, mtp_hlast_floats(), mtp_planes(s, s.snap_pos));
    out.tokens = s.snap_tokens, out.pos = s.snap_pos, out.commit = 0, out.parity = 0,
    out.rope_delta = s.snap_rope_delta;
}

// The head's QSA layer (behind the target's): K, V and raw-key rows up to pos and its pool rows
std::vector<MtpPlane> Runner::mtp_planes(const Slot& s, int64_t pos) const {
    if (!has_mtp() || s.st.extra_raw.empty()) return {};
    const size_t kvb = (size_t)pos * layout_.kv, rawb = (size_t)pos * m_.hp().idx_dim * sizeof(float);
    const auto at = [](const Buf& b) { return (uint8_t*)b.b.contents; };
    return {{at(s.st.kv_k.back()), kvb, layout_.kv},
            {at(s.st.kv_v.back()), kvb, layout_.kv},
            {at(s.st.extra_raw.back()), rawb, (size_t)m_.hp().idx_dim * sizeof(float)},
            {at(s.st.idx_pool.back()), (size_t)layout_.pool_rows(pos) * layout_.pool, layout_.pool, layout_.idx_block}};
}

const uint8_t* Runner::stash_kv_rows(size_t plane, size_t row0) const {
    return metal::stash_kv_rows(cur().st, layout_, plane, row0);
}

size_t Runner::stash_bytes() const {
    const Slot& s = cur();
    if (!s.snap) return 0;
    const size_t head = has_mtp() ? mtp_stash_bytes(mtp_hlast_floats(), mtp_planes(s, s.snap_pos)) : 0;
    return backend::snap_total_bytes(layout_.recurrent + 4 + head, s.snap_pos * layout_.kv_row(),
                                     layout_.n_qsa * layout_.pool_rows(s.snap_pos) * layout_.pool);
}

bool Runner::snap_fits(const backend::HostSnap& in) const {
    return in.commit == 0 && in.parity == 0 && metal::snap_fits(layout_, in, max_ctx_);
}

void Runner::unstash(const backend::HostSnap& in) {
    check_idle("unstash");
    if (!snap_fits(in)) throw std::runtime_error("Metal backend: stash of another layout");
    Slot& s = cur();
    ensure_slot_kv(s, in.pos);
    metal::unstash(s.st, layout_, in);
    s.snap_tokens = in.tokens, s.snap_pos = in.pos, s.snap_rope_delta = in.rope_delta, s.snap = true;
    s.mtp.on_unstash_reset();
    s.hlast.clear(), s.hout.clear(), s.ahead.clear(), s.snap_mtp = MtpMark{};
    // With the head part the head goes on where the stash left it, without catching up
    if (has_mtp() && mtp_stash_read(in.dring, in.pos, mtp_hlast_floats(), mtp_planes(s, in.pos), s.snap_mtp)) {
        s.mtp.on_unstash_with_head(in.pos, s.snap_mtp.valid, s.snap_mtp.hlast_pos);
        s.hlast = s.snap_mtp.hlast;
    }
    load_state();
}

// The full step; on too little RAM halfway between the present cells and it, down to the positions themselves. The
// growth must fit into the RAM that can still be taken: the new cells plus one layer's buffers, which exist twice
// during the copy.
bool Runner::kv_reserve(int64_t positions) {
    Slot& s = cur();
    const int64_t need = std::clamp<int64_t>(positions, 0, max_ctx_), have = s.st.kv_cap;
    if (need <= have || s.st.kv_k.empty()) return true;
    const size_t layers = s.st.kv_k.size(), n_qsa = std::max<size_t>(layout_.n_qsa, 1);
    auto fits = [&](int64_t cap) {
        const size_t grow = (kv_bytes_at(cap) - kv_bytes_at(have)) * layers / n_qsa;
        const size_t take = grow + kv_bytes_at(cap) / n_qsa;  // whole bytes per layer, as before
        return static_cast<double>(take) <= backend::free_ram_bytes();
    };
    // Never below a quarter of the present rows more: each new row then costs at most 4 copied rows, so the copies
    // stay linear in the positions instead of one copy of everything per pass
    const int64_t least = std::min(max_ctx_, std::max(need, have + have / 4));
    int64_t cap = backend::kv_next_step(have, need, max_ctx_);
    while (!fits(cap)) {
        if (cap <= least) {
            std::fprintf(stderr, "KV of slot %d cannot grow to %lld positions: %.2f GB of RAM free\n", cur_,
                         (long long)need, backend::free_ram_bytes() / 1e9);
            return false;
        }
        cap = std::max(least, have + (cap - have) / 2);
    }
    const int64_t live = backend::live_kv_pos({s.pos, s.snap_pos, s.snap, has_mtp(), s.mtp.pos, s.mtp.nb});
    try {
        grow_seq_kv(dev_, s.st, m_.hp(), cap, live);
    } catch (const std::runtime_error& e) {
        std::fprintf(stderr, "KV of slot %d cannot grow to %lld positions: %s\n", cur_, (long long)cap, e.what());
        return false;
    }
    return true;
}

}  // namespace tona::metal
