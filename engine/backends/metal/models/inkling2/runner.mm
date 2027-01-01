// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/inkling2/runner.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "base/nan_guard.h"
#include "core/host_logits.h"
#include "models/inkling/kv_format.h"

namespace tona::metal::ink {

namespace {

constexpr int NLL_ROWS = 64;

void finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) throw std::runtime_error(std::string("Metal: pass failed: ") + cb.error.description.UTF8String);
}

void blit_rings(id<MTLCommandBuffer> cb, const RingState& from, RingState& to) {
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    const std::vector<Buf> a = ring_buffers(from), b = ring_buffers(to);
    for (size_t i = 0; i < a.size(); i++)
        [blit copyFromBuffer:a[i].b sourceOffset:0 toBuffer:b[i].b destinationOffset:0 size:a[i].b.length];
    [blit endEncoding];
}

Layout layout_of(const Inkling2Hparams& h, const Pass& pass) {
    Layout l;
    const uint64_t kv_dim = (uint64_t)h.n_head_kv * h.head_dim;
    l.kv_stride = (uint64_t)inkling::visit_row_bytes(h, inkling::kv_format_for(h));
    const uint64_t loc_b = (uint64_t)pass.rcap() * kv_dim * 4;
    const uint64_t conv_b = (uint64_t)pass.hcap() * (2 * kv_dim + 2 * (uint64_t)h.d) * 4;
    for (const Inkling2Visit& v : h.schedule()) {
        l.ring_bytes += conv_b;
        if (h.is_local(v.layer))
            l.ring_bytes += loc_b;
        else
            l.n_global++;
    }
    return l;
}

}  // namespace

std::vector<Buf> ring_buffers(const RingState& r) {
    std::vector<Buf> all(r.local_kv);
    all.insert(all.end(), r.hist_k.begin(), r.hist_k.end());
    all.insert(all.end(), r.hist_v.begin(), r.hist_v.end());
    all.insert(all.end(), r.hist_o.begin(), r.hist_o.end());
    all.insert(all.end(), r.hist_f.begin(), r.hist_f.end());
    return all;
}

Runner::Runner(Device& dev, Weights& w, const Inkling2LoopModel& m, const RunnerCfg& cfg)
    : dev_(dev),
      pass_(dev, w, m, cfg.max_ctx, cfg.chunk),
      layout_(layout_of(m.hp(), pass_)),
      max_ctx_(cfg.max_ctx),
      vocab_(m.hp().vocab_real),
      d_model_(m.hp().d),
      chunk_(cfg.chunk) {
    logits_ = dev.floats((uint64_t)BMAX * backend::SMAX * vocab_);
    life_.init(cfg.seqs);
    for (int i = 0; i < cfg.seqs; i++) slots_.push_back(std::make_unique<Slot>());
    life_.set_base_bytes(alloc_slot(0));
    if (cfg.drafter) {
        dspark_ =
            std::make_unique<DSpark>(dev_, *cfg.drafter,
                                     DsparkCfg{max_ctx_, (int64_t)m.hp().d, (int64_t)m.hp().vocab_real,
                                               (int64_t)m.hp().vocab, chunk_, static_cast<int64_t>(pass_.visits())});
        pass_.set_feat_targets(dspark_->target_layers());
    }
}

const Slot& Runner::at(int s) const {
    if (s < 0 || s >= seqs()) throw std::out_of_range("Metal backend: no slot " + std::to_string(s));
    return *slots_[s];
}

void Runner::check_idle(const char* what) const {
    if (!cur().pass.empty()) throw std::logic_error(std::string("Metal backend: ") + what + " before commit");
}

size_t Runner::alloc_slot(int s) {
    const uint64_t before = dev_.allocated();
    slots_[s]->st = pass_.make_state();
    return dev_.allocated() - before;
}

void Runner::free_slot(int s) {
    State& st = slots_[s]->st;
    for (RingState* r : {&st.live, &st.saved}) {
        for (std::vector<Buf>* v : {&r->local_kv, &r->hist_k, &r->hist_v, &r->hist_o, &r->hist_f})
            for (Buf& b : *v) dev_.release(b);
    }
    for (Buf& b : st.global_kv) dev_.release(b);
    *slots_[s] = Slot{};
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

bool Runner::set_image_rows(const backend::ImageRows* rows) {
    if (rows && rows->width != static_cast<int>(d_model_)) return false;
    image_rows_ = rows;
    return true;
}

void Runner::run(Slot& s, const int32_t* tok, int nb, const Buf& logits) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        ComputeEncoderGuard enc_guard{enc, &pass_.concurrent, true};
        const PassIn in{tok, nb, s.pos, logits, false, nullptr, 0, image_rows_};
        pass_.begin(enc, in);
        for (uint32_t vi = 0; vi < pass_.visits(); vi++) pass_.visit(enc, s.st, in, vi);
        pass_.finish(enc, in);
        enc_guard.end();
        finish(cb);
    }
    const uint32_t n = pass_.router_nans();
    nans_ += n;
    nan::report("router logits", n, "position " + std::to_string(s.pos));
    last_feat_stride_ = nb;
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
        const PassIn in{tok, total, 0, logits_, false, batch, k, image_rows_};
        pass_.begin(enc, in);
        for (uint32_t vi = 0; vi < pass_.visits(); vi++) pass_.visit(enc, *batch[0].st, in, vi);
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
    for (int i = 0; i < k; i++) ensure_kv(slots[i], at(slots[i]).pos + n[i]);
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

void Runner::commit(int m) {
    Slot& s = cur_mut();
    const int nb = (int)s.pass.size();
    if (m < 1 || m > nb) throw std::logic_error("Metal backend: commit outside 1..nb of the pass");
    s.tokens.insert(s.tokens.end(), s.pass.begin(), s.pass.begin() + m);
    s.pos += m;
    s.pass.clear();
}

void Runner::prefill(const int32_t* tok, int n, std::vector<float>* nll) {
    dev_.touch();
    check_idle("prefill");
    Slot& s = cur_mut();
    if (s.pos + n > max_ctx_) throw std::runtime_error("Metal backend: prefill exceeds max_ctx");
    ensure_kv(cur_, s.pos + n);  // the whole prompt before its first chunk
    if (nll) nll->assign(n > 1 ? n - 1 : 0, 0.0f);
    ScopedBuf rows{dev_, nll ? dev_.floats((uint64_t)NLL_ROWS * vocab_) : Buf{}};
    for (int done = 0; done < n;) {
        if (aborted()) throw backend::PrefillAborted();  // nothing is in flight between chunks
        const int nb = std::min(chunk_, n - done);
        @autoreleasepool {
            if (!by_visit(s.st, {tok + done, nb, s.pos, {}, true, nullptr, 0, image_rows_}, chunk_backup(s, nb)))
                throw backend::PrefillAborted();  // the rings are back: the slot is at the last whole chunk
            if (nll) {
                for (int t = 0; t < nb && done + t + 1 < n; t += NLL_ROWS) {
                    const int m = std::min(NLL_ROWS, std::min(nb - t, n - 1 - (done + t)));
                    id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    ComputeEncoderGuard enc_guard{enc};
                    pass_.head(enc, t, m, rows.get());
                    enc_guard.end();
                    finish(cb);
                    for (int i = 0; i < m; i++) {
                        if (backend::is_virtual_token(tok[done + t + i + 1])) continue;
                        (*nll)[done + t + i] = (float)backend::neg_log_p(rows.get().f32() + (size_t)i * vocab_, vocab_,
                                                                         tok[done + t + i + 1]);
                    }
                }
            }
        }
        const uint32_t nr = pass_.router_nans();
        nans_ += nr;
        nan::report("router logits", nr, "position " + std::to_string(s.pos));
        if (dspark_) dspark_->inject(pass_.feat_buf(), nb, nb, s.pos);
        last_feat_stride_ = nb;
        s.tokens.insert(s.tokens.end(), tok + done, tok + done + nb);
        s.pos += nb, done += nb;
    }
}

void Runner::inject_dspark(int m) {
    if (!dspark_ || m <= 0) return;
    dev_.touch();
    const Slot& s = cur();
    if (m > last_feat_stride_ || m > s.pos)
        throw std::logic_error("Metal backend (inkling2_loop): invalid DSpark inject count");
    dspark_->inject(pass_.feat_buf(), m, last_feat_stride_, s.pos - m);
}

void Runner::draft(int m, int32_t anchor, const float* emb, int nb, std::vector<int32_t>& toks,
                   std::vector<float>& probs) {
    if (!dspark_) throw std::runtime_error("Metal backend (inkling2_loop): draft without DSpark drafter");
    dev_.touch();
    const Slot& s = cur();
    ensure_kv(cur_, s.pos + nb);
    if (m > last_feat_stride_ || m > s.pos)
        throw std::logic_error("Metal backend (inkling2_loop): draft of features no pass of this chat left");
    if (m > 0) dspark_->inject(pass_.feat_buf(), m, last_feat_stride_, s.pos - m);
    dspark_->draft({anchor, emb, s.pos, nb, pass_.lm_head()}, toks, probs);
}

void Runner::reset() {
    Slot& s = cur_mut();
    shrink_kv(cur_);
    for (const Buf& b : ring_buffers(s.st.live)) {
        if (b.b) std::memset(b.b.contents, 0, b.b.length);
    }
    if (dspark_) dspark_->reset_state();
    last_feat_stride_ = 0;  // the features of the last pass belong to the conversation before
    s.pos = 0, s.snap_pos = 0, s.snap = false;
    s.tokens.clear(), s.snap_tokens.clear(), s.pass.clear(), s.dspark_saved.clear();
}

void Runner::save_state() {
    check_idle("save_state");
    Slot& s = cur_mut();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        blit_rings(cb, s.st.live, s.st.saved);
        finish(cb);
    }
    if (dspark_) {
        s.dspark_saved.resize(dspark_->state_bytes());
        dspark_->export_state(s.dspark_saved.data());
    }
    s.snap_pos = s.pos, s.snap_tokens = s.tokens, s.snap = true;
}

void Runner::load_state() {
    Slot& s = cur_mut();
    if (!s.snap) throw std::logic_error("Metal backend: load_state without save_state");
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        blit_rings(cb, s.st.saved, s.st.live);
        finish(cb);
    }
    if (dspark_ && !s.dspark_saved.empty()) dspark_->import_state(s.dspark_saved.data());
    s.pos = s.snap_pos, s.tokens = s.snap_tokens, s.pass.clear();
}

size_t Runner::state_bytes() const { return (size_t)layout_.ring_bytes + (dspark_ ? dspark_->state_bytes() : 0); }

size_t Runner::kv_row_bytes() const { return (size_t)layout_.kv_row() + (dspark_ ? dspark_->kv_row_bytes() : 0); }

size_t Runner::stash_bytes() const {
    const Slot& s = cur();
    if (!s.snap || s.snap_pos == 0) return 0;
    return state_bytes() + (size_t)s.snap_pos * kv_row_bytes();
}

bool Runner::snap_fits(const backend::HostSnap& in) const {
    if (in.pos < 0 || in.pos > max_ctx_ || in.tokens.size() != (size_t)in.pos) return false;
    if (in.pos == 0) return in.state.empty() && in.kv_size() == 0 && in.pool.empty();
    return in.state.size() == state_bytes() && in.kv_size() == (size_t)in.pos * kv_row_bytes() && in.pool.empty();
}

void Runner::stash(backend::HostSnap& out) const {
    check_idle("stash");
    const Slot& s = cur();
    if (!s.snap || s.snap_pos == 0) {
        out = {};
        return;
    }
    out.pos = s.snap_pos, out.tokens = s.snap_tokens;
    out.state.resize(state_bytes());
    uint8_t* dst = out.state.data();
    for (const Buf& b : ring_buffers(s.st.saved)) {
        std::memcpy(dst, b.b.contents, b.b.length);
        dst += b.b.length;
    }
    if (dspark_) std::memcpy(dst, s.dspark_saved.data(), s.dspark_saved.size());
    const size_t kv_each = (size_t)s.snap_pos * layout_.kv_stride;
    out.kv.resize((size_t)s.snap_pos * kv_row_bytes());
    uint8_t* kdst = out.kv.data();
    for (const Buf& b : s.st.global_kv) {
        std::memcpy(kdst, b.b.contents, kv_each);
        kdst += kv_each;
    }
    if (dspark_) dspark_->export_kv(kdst, s.snap_pos);
    out.pool.clear();
    out.dring.clear();
}

// One plane per global-attention layer buffer (kv_stride bytes per position), then the K and V caches of the DSpark
// drafter, in the order stash() copies them
std::vector<size_t> Runner::stash_plane_bytes() const {
    std::vector<size_t> v(cur().st.global_kv.size(), layout_.kv_stride);
    if (dspark_) {
        std::vector<std::pair<const uint8_t*, size_t>> d;
        dspark_->kv_planes(d);
        for (const auto& p : d) v.push_back(p.second);
    }
    return v;
}

// What stash() fills except the KV rows (the sliding-window rings and the tokens)
void Runner::stash_head(backend::HostSnap& out) const {
    check_idle("stash");
    const Slot& s = cur();
    out = {};
    if (!s.snap || s.snap_pos == 0) return;
    out.pos = s.snap_pos, out.tokens = s.snap_tokens;
    out.state.resize(state_bytes());
    uint8_t* dst = out.state.data();
    for (const Buf& b : ring_buffers(s.st.saved)) {
        std::memcpy(dst, b.b.contents, b.b.length);
        dst += b.b.length;
    }
    if (dspark_) std::memcpy(dst, s.dspark_saved.data(), s.dspark_saved.size());
}

// Row `row0` of the plane: shared memory, read where it lies. Rows below snap_pos do not change after the save point.
const uint8_t* Runner::stash_kv_rows(size_t plane, size_t row0) const {
    const auto& g = cur().st.global_kv;
    if (plane < g.size()) return static_cast<const uint8_t*>(g[plane].b.contents) + row0 * layout_.kv_stride;
    std::vector<std::pair<const uint8_t*, size_t>> d;
    dspark_->kv_planes(d);
    const auto& [buf, row] = d.at(plane - g.size());
    return buf + row0 * row;
}

void Runner::unstash(const backend::HostSnap& in) {
    check_idle("unstash");
    Slot& s = cur_mut();
    if (!snap_fits(in)) throw std::logic_error("Metal backend: snapshot size mismatch");
    if (in.pos == 0) {
        reset();
        return;
    }
    ensure_kv(cur_, in.pos);
    const uint8_t* src = in.state.data();
    for (Buf& b : ring_buffers(s.st.saved)) {
        std::memcpy(b.b.contents, src, b.b.length);
        src += b.b.length;
    }
    if (dspark_) s.dspark_saved.assign(src, src + dspark_->state_bytes());
    const size_t kv_each = (size_t)in.pos * layout_.kv_stride;
    const uint8_t* ksrc = in.kv_data();
    for (Buf& b : s.st.global_kv) {
        std::memcpy(b.b.contents, ksrc, kv_each);
        ksrc += kv_each;
    }
    if (dspark_) dspark_->import_kv(ksrc, in.pos);
    s.snap_pos = in.pos, s.snap_tokens = in.tokens, s.snap = true;
    last_feat_stride_ = 0;  // the features of the last pass belong to the conversation before
    load_state();
}

}  // namespace tona::metal::ink
