// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/qwen35moe/runner.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/metal/mtp_stash.h"
#include "backends/metal/slot_kv.h"
#include "base/env.h"
#include "base/nan_guard.h"
#include "core/host_logits.h"
#include "core/memory/snap_layout.h"

namespace tona::metal::q35 {

namespace {

constexpr int NLL_ROWS = 64;  // prefill tokens per LM head slice: 64 × vocab floats (64 MB for 248k)

void finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) throw std::runtime_error(std::string("Metal: pass failed: ") + cb.error.description.UTF8String);
}

std::vector<Buf> buffers(const Recurrent& r) {
    std::vector<Buf> all(r.state);
    all.insert(all.end(), r.win.begin(), r.win.end());
    return all;
}

void blit_all(id<MTLCommandBuffer> cb, const Recurrent& from, Recurrent& to) {
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    const std::vector<Buf> a = buffers(from), b = buffers(to);
    for (size_t i = 0; i < a.size(); i++)
        [blit copyFromBuffer:a[i].b sourceOffset:0 toBuffer:b[i].b destinationOffset:0 size:a[i].b.length];
    [blit endEncoding];
}

Layout layout_of(const Qwen35Hparams& h, bool kv_fp16, bool kv8) {
    const DeltaNetDims D = h.deltanet();
    const uint64_t ch = 2 * D.k_dim() + D.v_dim();
    Layout l;
    for (uint32_t i = 0; i < h.n_layer; i++) {
        if (h.is_attn(i)) {
            l.n_attn++;
            continue;
        }
        l.recurrent += ((uint64_t)h.dn_v_heads * 128 * 128 + (uint64_t)(h.dn_conv - 1) * ch) * 4;
    }
    // an int8 plane: hd values and hd / 32 f32 scales per KV head (kernels/kv_q8.metal)
    l.kv = kv8 ? (uint64_t)h.n_head_kv * h.head_dim * 9 / 8 : (uint64_t)h.n_head_kv * h.head_dim * (kv_fp16 ? 2 : 4);
    l.kv_format = kv8 ? "Int8" : kv_fp16 ? "F16" : "F32";
    return l;
}

}  // namespace

Runner::Runner(Device& dev, Weights& w, const Qwen35MoeModel& m, int64_t max_ctx, int seqs, int chunk)
    : dev_(dev),
      pass_(dev, w, m, max_ctx, chunk, m.hp().n_mtp > 0 && !env::flag("TONA_NO_MTP")),
      layout_(layout_of(m.hp(), pass_.kv_fp16(), pass_.kv_q8())),
      max_ctx_(max_ctx),
      vocab_(m.hp().vocab),
      chunk_(chunk),
      m_(m) {
    logits_ = dev.floats((uint64_t)BMAX * backend::SMAX * vocab_);
    if (m.hp().n_mtp > 0 && !env::flag("TONA_NO_MTP")) mtp_setup(m);
    for (int i = 0; i < seqs; i++) slots_.push_back(std::make_unique<Slot>());
    life_.init(seqs);
    life_.set_base_bytes(alloc_slot(0, first_cells(0)));
}

void Runner::check_idle(const char* what) const {
    if (!cur().pass.empty()) throw std::logic_error(std::string("Metal backend: ") + what + " before commit");
}

void Runner::use(int s) {
    if (s < 0 || s >= seqs()) throw std::out_of_range("Metal backend: no slot " + std::to_string(s));
    activate_slot(s);
    cur_ = s;
}

// A decode pass is short (tens of ms): one command buffer
void Runner::run(Slot& s, const int32_t* tok, int nb, const Buf& logits, bool backup) {
    fw_ = {&s, s.pos, nb};
    const bool split = backup && fast_rollback_;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        if (backup && !split) blit_all(cb, s.st.live, s.st.backup);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        ComputeEncoderGuard enc_guard{enc, &pass_.concurrent, true};
        const PassIn in{tok, nb, s.pos, logits, false, nullptr, 0, split, s.rope_delta, nullptr};
        pass_.begin(enc, in);
        for (uint32_t l = 0; l < pass_.layers(); l++) pass_.layer(enc, s.st, in, l);
        pass_.finish(enc, in);
        enc_guard.end();
        finish(cb);
    }
    if (split) std::swap(s.st.live, s.st.backup);
    if (hpass_per_slot_ && has_mtp()) {
        const uint64_t n = (uint64_t)nb * m_.hp().d;
        const float* R = pass_.residual().f32();
        s.hpass.assign(R, R + n);
        s.hpass_pos = s.pos, s.hpass_n = nb;
    }
    const uint32_t n = pass_.router_nans();
    nans_ += n;
    nan::report("router logits", n, "position " + std::to_string(s.pos));
}

void Runner::run_batch(const int* slots, const int* n, int k, const int32_t* tok, bool backup) {
    BatchSlot batch[backend::SMAX];
    int total = 0;
    for (int i = 0; i < k; i++) {
        Slot& s = *slots_[slots[i]];
        batch[i] = {&s.st, s.pos, total, n[i], s.rope_delta};
        total += n[i];
    }
    fw_ = {slots_[slots[0]].get(), batch[0].pos, n[0]};
    const bool split = backup && fast_rollback_;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        if (backup && !split)
            for (int i = 0; i < k; i++)
                if (n[i] > 1) blit_all(cb, batch[i].st->live, batch[i].st->backup);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        ComputeEncoderGuard enc_guard{enc, &pass_.concurrent, true};
        const PassIn in{tok, total, 0, logits_, false, batch, k, split};
        pass_.begin(enc, in);
        for (uint32_t l = 0; l < pass_.layers(); l++) pass_.layer(enc, *batch[0].st, in, l);
        pass_.finish(enc, in);
        enc_guard.end();
        finish(cb);
    }
    if (split)
        for (int i = 0; i < k; i++)
            if (n[i] > 1) std::swap(batch[i].st->live, batch[i].st->backup);
    const uint64_t d = m_.hp().d;
    const float* R = pass_.residual().f32();
    for (int i = 0; i < k; i++) {
        Slot& s = *slots_[slots[i]];
        if (hpass_per_slot_ && has_mtp()) {
            const float* src = R + (uint64_t)batch[i].row0 * d;
            s.hpass.assign(src, src + (uint64_t)n[i] * d);
            s.hpass_pos = s.pos, s.hpass_n = n[i];
        }
        s.pass.assign(tok + batch[i].row0, tok + batch[i].row0 + n[i]);
    }
    const uint32_t nr = pass_.router_nans();
    nans_ += nr;
    nan::report("router logits", nr, "position " + std::to_string(batch[0].pos));
}

const float* Runner::forward(const int* slots, const int* n, int k, const int32_t* tok, bool backup) {
    dev_.touch();
    if (k < 1 || k > seqs()) throw std::logic_error("Metal backend: forward over no or too many slots");
    int total = 0;
    for (int i = 0; i < k; i++) {
        if (!at(slots[i]).pass.empty()) throw std::logic_error("Metal backend: forward without commit");
        if (n[i] < 1 || n[i] > BMAX) throw std::logic_error("Metal backend: pass width outside 1..8");
        if (!life_.active(slots[i])) throw std::logic_error("Metal backend: forward on a slot without storage");
        ensure_kv(*slots_[slots[i]], at(slots[i]).pos + n[i]);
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

// m < nb: the recurrent state from the backup and the DeltaNet recurrence of the m tokens from the kept inputs (as the
// Coder's Runner::commit); K and V rows behind the new position are never read
void Runner::commit(int m) {
    Slot& s = cur();
    const int nb = (int)s.pass.size();
    if (m < 1 || m > nb) throw std::logic_error("Metal backend: commit outside 1..nb of the pass");
    if (m < nb) {
        if (fast_rollback_) std::swap(s.st.live, s.st.backup);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
            if (!fast_rollback_) blit_all(cb, s.st.backup, s.st.live);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ComputeEncoderGuard enc_guard{enc};
            pass_.replay_dn(enc, s.st, m);
            enc_guard.end();
            finish(cb);
        }
        if (fw_.s == &s) fw_.n = m;
        if (s.hpass_n > 0) s.hpass_n = m;
    }
    s.tokens.insert(s.tokens.end(), s.pass.begin(), s.pass.begin() + m);
    s.pos += m;
    s.pass.clear();
}

// A command buffer per part: the embedding, each layer up to its attention slices and its routed experts, the end;
// a prefill layer of 512 tokens stays near 0.1 s (metal/AGENTS.md: every command buffer at most 0.5 s)
void Runner::by_layer(State& st, const PassIn& in) {
    struct TimedCb {
        id<MTLCommandBuffer> cb;
        uint64_t pos = 0;
        uint32_t tok = 0;
    };
    std::vector<TimedCb> cbs;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    uint64_t cur_pos = 0;
    uint32_t cur_tok = 0;
    {
        ComputeEncoderGuard enc_guard{enc};
        PassSplitGuard guard{pass_.split,
                             [&](const char* name) {
                                 enc_guard.end();
                                 [cb commit];
                                 cbs.push_back({cb, cur_pos, cur_tok});
                                 const bool is_att = std::strcmp(name, kAttend) == 0;
                                 cur_pos = is_att ? pass_.attend_pos : 0;
                                 cur_tok = is_att ? pass_.attend_tok : 0;
                                 cb = [dev_.queue() commandBuffer];
                                 return enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                             },
                             &pass_.concurrent, true};
        const uint32_t layers = pass_.layers();
        for (uint32_t part = 0; part < layers + 2; part++) {
            cb = [dev_.queue() commandBuffer];
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            cur_pos = 0, cur_tok = 0;
            if (part == 0)
                pass_.begin(enc, in);
            else if (part <= layers)
                pass_.layer(enc, st, in, part - 1);
            else
                pass_.finish(enc, in);
            enc_guard.end();
            [cb commit];
            cbs.push_back({cb, cur_pos, cur_tok});
        }
    }
    for (const TimedCb& c : cbs) {
        [c.cb waitUntilCompleted];
        if (c.cb.error)
            throw std::runtime_error(std::string("Metal: prefill failed: ") + c.cb.error.description.UTF8String);
        if (c.tok > 0) {
            double sec = c.cb.GPUEndTime - c.cb.GPUStartTime;
            if (sec <= 0.0) sec = c.cb.kernelEndTime - c.cb.kernelStartTime;
            pass_.attn_sizer().observe(c.pos, c.tok, sec);
        }
    }
}

void Runner::prefill_chunk(Slot& s, const int32_t* tok, int nb, std::vector<float>* nll, size_t at, int64_t total) {
    // The target's h before the chunk for its first MTP entry, before the chunk overwrites the residual
    std::vector<float> h0;
    if (const float* h = has_mtp() ? trunk_h(s, s.pos - 1) : nullptr) h0.assign(h, h + m_.hp().d);
    fw_ = {&s, s.pos, nb};
    @autoreleasepool {
        by_layer(s.st, PassIn{tok, nb, s.pos, Buf{}, true, nullptr, 0, false, s.rope_delta, image_rows_});
    }
    const uint32_t n = pass_.router_nans();
    nans_ += n;
    nan::report("router logits", n, "position " + std::to_string(s.pos));
    s.tokens.insert(s.tokens.end(), tok, tok + nb);
    s.pos += nb;
    if (image_rows_ && !image_rows_->rope.empty()) s.rope_delta = backend::rope_delta_after(image_rows_->rope, s.pos);
    for (int t0 = 0; nll && t0 < nb && (int64_t)at + t0 + 1 < total; t0 += NLL_ROWS) {
        const int k = (int)std::min<int64_t>({NLL_ROWS, nb - t0, total - 1 - (int64_t)at - t0});
        nll_of(tok + t0 + 1, t0, k, nll->data() + at + t0);  // tok runs on past the chunk to the end of the prompt
    }
    if (has_mtp()) mtp_prefill(s, tok, nb, h0.empty() ? nullptr : h0.data());  // after nll_of: both use xn_
    s.hpass_n = 0;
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
    for (int t = 0; t < n; t++) {
        if (backend::is_virtual_token(next[t])) continue;
        out[t] = (float)backend::neg_log_p(head_.f32() + (size_t)t * vocab_, vocab_, next[t]);
    }
}

void Runner::prefill(const int32_t* tok, int n, std::vector<float>* nll) {
    check_idle("prefill");
    dev_.touch();
    if (nll) nll->assign(n > 1 ? n - 1 : 0, 0.0f);
    Slot& s = cur();
    ensure_kv(s, s.pos + n);  // the whole prompt before its first chunk
    for (int at = 0; at < n; at += chunk_) {
        if (aborted()) throw backend::PrefillAborted();  // between chunks nothing is in flight
        prefill_chunk(s, tok + at, std::min(chunk_, n - at), nll, at, n);
    }
}

void Runner::copy(const Recurrent& from, Recurrent& to) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        blit_all(cb, from, to);
        finish(cb);
    }
}

void Runner::reset() {
    Slot& s = cur();
    for (Recurrent* r : {&s.st.live, &s.st.backup, &s.st.saved})
        for (const Buf& b : buffers(*r)) std::memset(b.b.contents, 0, b.b.length);
    s.tokens.clear(), s.pass.clear(), s.snap_tokens.clear();
    s.pos = s.snap_pos = 0;
    s.rope_delta = s.snap_rope_delta = 0;
    s.snap = false;
    s.mtp.on_reset(), s.mtp.nb = 0, fw_.n = 0, s.hpass_n = 0;
    pass_.shrink_kv(s.st, first_cells(cur_));
}

// The save point keeps only the recurrent part: K and V rows before the position are never written again. The MTP
// layer's entries below its `valid` are not either, so its mark is kept for the stash (mtp_stash.h)
void Runner::save_state() {
    check_idle("save_state");
    Slot& s = cur();
    copy(s.st.live, s.st.saved);
    s.snap_pos = s.pos, s.snap_tokens = s.tokens, s.snap_rope_delta = s.rope_delta, s.snap = true;
    if (!has_mtp()) return;
    s.mtp.on_save();
    const bool h = s.mtp.snap_hlast_pos >= 0 && s.mtp.snap_hlast_pos < s.pos && s.hlast.size() == m_.hp().d;
    s.snap_mtp = {std::min(s.mtp.snap_valid, s.pos), h ? s.mtp.snap_hlast_pos : -1, h ? s.hlast : std::vector<float>{}};
}

void Runner::load_state() {
    Slot& s = cur();
    if (!s.snap || !s.pass.empty())
        throw std::runtime_error("Metal backend: load_state without a save point or before commit");
    copy(s.st.saved, s.st.live);
    s.pos = s.snap_pos, s.tokens = s.snap_tokens, s.rope_delta = s.snap_rope_delta;
    s.mtp.valid = std::min(s.mtp.valid, s.pos), s.mtp.nb = 0, s.mtp.scan = 0, fw_.n = 0, s.hpass_n = 0;
}

// The MTP layer's K and V rows up to pos (the last of kv_k and kv_v), for its part of a stash
std::vector<MtpPlane> Runner::mtp_planes(const Slot& s, int64_t pos) const {
    if (!has_mtp()) return {};
    const size_t bytes = (size_t)pos * layout_.kv;
    return {{(uint8_t*)s.st.kv_k.back().b.contents, bytes, layout_.kv},
            {(uint8_t*)s.st.kv_v.back().b.contents, bytes, layout_.kv}};
}

void Runner::stash_state(const Slot& s, backend::HostSnap& out) const {
    out.state.resize(layout_.recurrent + 4);
    uint8_t* p = out.state.data();
    for (const Buf& b : buffers(s.st.saved)) std::memcpy(p, b.b.contents, b.b.length), p += b.b.length;
    std::memset(p, 0, 4);
    out.dring.clear();
    if (has_mtp()) mtp_stash_write(out.dring, s.snap_pos, s.snap_mtp, m_.hp().d, mtp_planes(s, s.snap_pos));
    out.pool.clear();
    out.tokens = s.snap_tokens, out.pos = s.snap_pos, out.commit = 0, out.parity = 0,
    out.rope_delta = s.snap_rope_delta;
}

// The save point's recurrent part, the first pos rows of K and V of every attention layer and the MTP part into RAM
void Runner::stash(backend::HostSnap& out) const {
    const Slot& s = cur();
    if (!s.snap) throw std::runtime_error("Metal backend: stash without a save point");
    stash_state(s, out);
    const uint64_t kvb = s.snap_pos * layout_.kv;
    out.kv.resize((uint64_t)layout_.n_attn * 2 * kvb);
    uint8_t* k = out.kv.data();
    for (uint32_t i = 0; i < layout_.n_attn; i++) {
        std::memcpy(k, s.st.kv_k[i].b.contents, kvb), k += kvb;
        std::memcpy(k, s.st.kv_v[i].b.contents, kvb), k += kvb;
    }
}

// What stash() fills except the KV rows: the pieces of the file path read those where they lie
void Runner::stash_head(backend::HostSnap& out) const {
    const Slot& s = cur();
    if (!s.snap) throw std::runtime_error("Metal backend: stash without a save point");
    stash_state(s, out);
    out.kv.clear();
}

// Row `row0` of plane `plane` of the save point: plane 2i is K and 2i + 1 is V of attention layer i, as in stash().
// K and V below snap_pos do not change while later passes append behind it (the caller reads between passes).
const uint8_t* Runner::stash_kv_rows(size_t plane, size_t row0) const {
    const Slot& s = cur();
    const Buf& b = plane % 2 == 0 ? s.st.kv_k[plane / 2] : s.st.kv_v[plane / 2];
    return static_cast<const uint8_t*>(b.b.contents) + row0 * layout_.kv;
}

size_t Runner::stash_bytes() const {
    const Slot& s = cur();
    if (!s.snap) return 0;
    const size_t head = has_mtp() ? mtp_stash_bytes(m_.hp().d, mtp_planes(s, s.snap_pos)) : 0;
    return backend::snap_total_bytes(layout_.recurrent + 4 + head, s.snap_pos * layout_.kv_row(), 0);
}

bool Runner::snap_fits(const backend::HostSnap& in) const {
    return in.commit == 0 && in.parity == 0 && backend::snap_pos_ok(in, max_ctx_) &&
           in.state.size() == layout_.recurrent + 4 && in.kv_size() == (size_t)in.pos * layout_.kv_row() &&
           in.pool.empty();
}

void Runner::unstash(const backend::HostSnap& in) {
    check_idle("unstash");
    if (!snap_fits(in)) throw std::runtime_error("Metal backend: stash of another layout");
    Slot& s = cur();
    ensure_kv(s, in.pos);
    const uint8_t* p = in.state.data();
    for (const Buf& b : buffers(s.st.saved)) std::memcpy(b.b.contents, p, b.b.length), p += b.b.length;
    const uint64_t kvb = in.pos * layout_.kv;
    const uint8_t* k = in.kv_data();
    for (uint32_t i = 0; i < layout_.n_attn; i++) {
        std::memcpy(s.st.kv_k[i].b.contents, k, kvb), k += kvb;
        std::memcpy(s.st.kv_v[i].b.contents, k, kvb), k += kvb;
    }
    s.snap_tokens = in.tokens, s.snap_pos = in.pos, s.snap_rope_delta = in.rope_delta, s.snap = true;
    s.mtp.on_unstash_reset();
    s.hlast.clear(), s.hout.clear(), s.snap_mtp = MtpMark{};
    // With the head part the MTP layer goes on where the stash left it, without catching up
    if (has_mtp() && mtp_stash_read(in.dring, in.pos, m_.hp().d, mtp_planes(s, in.pos), s.snap_mtp)) {
        s.mtp.on_unstash_with_head(in.pos, s.snap_mtp.valid, s.snap_mtp.hlast_pos);
        s.hlast = s.snap_mtp.hlast;
    }
    load_state();
}

}  // namespace tona::metal::q35
