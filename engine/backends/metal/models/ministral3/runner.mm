// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/ministral3/runner.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/metal/stop_queue.h"
#include "core/host_logits.h"
#include "core/memory/snap_layout.h"
#include "models/kv_int8.h"

namespace tona::metal::m3 {

namespace {

constexpr int NLL_ROWS = 64;

void finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) throw std::runtime_error(std::string("Metal: pass failed: ") + cb.error.description.UTF8String);
}

Layout layout_of(const Mistral3Hparams& h, const Pass& pass) {
    Layout l;
    l.n_layer = h.n_layer;
    l.kv_stride = (uint64_t)h.n_head_kv * h.head_dim * (pass.kv_fp16() ? 2u : 4u);
    l.kv_format = pass.kv_fp16() ? "F16" : "F32";
    if (pass.kv_int8()) {  // a row is K and V of every head plus the scales; kv_row() counts it as two strides
        l.kv_stride = (uint64_t)tona::kv8::row_bytes((int)h.n_head_kv, (int)h.head_dim) / 2;
        l.kv_format = "int8";
        l.int8 = true;
    }
    return l;
}

}  // namespace

Runner::Runner(Device& dev, Weights& w, const Mistral3Model& m, int64_t max_ctx, int seqs, int chunk)
    : dev_(dev),
      pass_(dev, w, m, max_ctx, chunk),
      layout_(layout_of(m.hp(), pass_)),
      max_ctx_(max_ctx),
      vocab_(m.hp().vocab),
      d_model_(m.hp().d),
      chunk_(chunk) {
    logits_ = dev.floats((uint64_t)BMAX * backend::SMAX * vocab_);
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
    for (Buf& b : st.kv_k) dev_.release(b);
    for (Buf& b : st.kv_v) dev_.release(b);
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
        for (uint32_t l = 0; l < pass_.layers(); l++) pass_.layer(enc, s.st, in, l);
        pass_.finish(enc, in);
        enc_guard.end();
        finish(cb);
    }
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
        for (uint32_t l = 0; l < pass_.layers(); l++) pass_.layer(enc, *batch[0].st, in, l);
        pass_.finish(enc, in);
        enc_guard.end();
        finish(cb);
    }
    for (int i = 0; i < k; i++) slots_[slots[i]]->pass.assign(tok + batch[i].row0, tok + batch[i].row0 + n[i]);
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

void Runner::commit(int m) {
    Slot& s = cur();
    const int nb = (int)s.pass.size();
    if (m < 1 || m > nb) throw std::logic_error("Metal backend: commit outside 1..nb of the pass");
    s.tokens.insert(s.tokens.end(), s.pass.begin(), s.pass.begin() + m);
    s.pos += m;
    s.pass.clear();
}

// One buffer per layer (and per attention slice). Buffer k + 1 is committed only after k finished and the stop was not
// asked (stop_queue.h): the cache is plain KV, so a stop leaves the rows of the chunk behind pos, where nothing reads
// them, and the slot at the chunk's start. False: the stop came.
bool Runner::by_layer(State& st, const PassIn& in) {
    struct Timed {
        uint64_t pos = 0;
        uint32_t tok = 0;
    };
    StopQueue q(true, [this] { return aborted(); });
    std::vector<Timed> timed;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    uint64_t cur_pos = 0;
    uint32_t cur_tok = 0;
    {
        ComputeEncoderGuard enc_guard{enc};
        PassSplitGuard guard{pass_.split,
                             [&](const char* name) {
                                 enc_guard.end();
                                 if (q.submit(cb, 1)) timed.push_back({cur_pos, cur_tok});
                                 const bool is_att = std::strcmp(name, kAttend) == 0;
                                 cur_pos = is_att ? pass_.attend_pos : 0;
                                 cur_tok = is_att ? pass_.attend_tok : 0;
                                 cb = [dev_.queue() commandBuffer];
                                 return enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                             },
                             &pass_.concurrent, true};
        const uint32_t layers = pass_.layers();
        for (uint32_t part = 0; part < layers + 2 && !q.stopped(); part++) {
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
            if (q.submit(cb, 1)) timed.push_back({cur_pos, cur_tok});
        }
    }
    q.drain();
    for (size_t i = 0; i < timed.size(); i++) {
        if (timed[i].tok == 0) continue;
        id<MTLCommandBuffer> c = q.ran()[i];
        double sec = c.GPUEndTime - c.GPUStartTime;
        if (sec <= 0.0) sec = c.kernelEndTime - c.kernelStartTime;
        pass_.attn_sizer().observe(timed[i].pos, timed[i].tok, sec);
    }
    return !q.stopped();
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

void Runner::prefill_chunk(Slot& s, const int32_t* tok, int nb, std::vector<float>* nll, size_t at, int64_t total) {
    @autoreleasepool {
        if (!by_layer(s.st, PassIn{tok, nb, s.pos, Buf{}, true, nullptr, 0, image_rows_}))
            throw backend::PrefillAborted();  // slot unchanged
    }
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

void Runner::reset() {
    Slot& s = cur();
    s.tokens.clear(), s.pass.clear(), s.snap_tokens.clear();
    s.pos = s.snap_pos = 0;
    s.snap = false;
}

void Runner::save_state() {
    check_idle("save_state");
    Slot& s = cur();
    s.snap_pos = s.pos, s.snap_tokens = s.tokens, s.snap = true;
}

void Runner::load_state() {
    Slot& s = cur();
    if (!s.snap || !s.pass.empty())
        throw std::runtime_error("Metal backend: load_state without a save point or before commit");
    s.pos = s.snap_pos, s.tokens = s.snap_tokens;
}

void Runner::stash(backend::HostSnap& out) const {
    const Slot& s = cur();
    if (!s.snap) throw std::runtime_error("Metal backend: stash without a save point");
    out.state.clear();
    out.pool.clear();
    const size_t kvb = (size_t)s.snap_pos * layout_.kv_stride;
    out.kv.resize((size_t)layout_.n_layer * 2 * kvb);
    uint8_t* p = out.kv.data();
    for (uint32_t l = 0; l < layout_.n_layer; l++) {
        if (layout_.int8) {  // one buffer per layer holds K, V and the scales of every position
            std::memcpy(p, s.st.kv_k[l].b.contents, 2 * kvb), p += 2 * kvb;
            continue;
        }
        std::memcpy(p, s.st.kv_k[l].b.contents, kvb), p += kvb;
        std::memcpy(p, s.st.kv_v[l].b.contents, kvb), p += kvb;
    }
    out.tokens = s.snap_tokens, out.pos = s.snap_pos, out.commit = 0, out.parity = 0;
}

// Planes as stash() copies them: in int8 one per layer (K, V and scales of a position, 2 * kv_stride bytes), otherwise
// K and V of each layer
std::vector<size_t> Runner::stash_plane_bytes() const {
    if (layout_.int8) return std::vector<size_t>(layout_.n_layer, 2 * layout_.kv_stride);
    return std::vector<size_t>(2 * (size_t)layout_.n_layer, layout_.kv_stride);
}

void Runner::stash_head(backend::HostSnap& out) const {
    const Slot& s = cur();
    if (!s.snap) throw std::runtime_error("Metal backend: stash without a save point");
    out.state.clear(), out.kv.clear(), out.pool.clear();
    out.tokens = s.snap_tokens, out.pos = s.snap_pos, out.commit = 0, out.parity = 0;
}

// Row `row0` of the plane in place (shared memory); the int8 buffer's first 2 * kv_stride * pos bytes are the rows
const uint8_t* Runner::stash_kv_rows(size_t plane, size_t row0) const {
    const Slot& s = cur();
    if (layout_.int8) return static_cast<const uint8_t*>(s.st.kv_k[plane].b.contents) + row0 * 2 * layout_.kv_stride;
    const Buf& b = plane % 2 == 0 ? s.st.kv_k[plane / 2] : s.st.kv_v[plane / 2];
    return static_cast<const uint8_t*>(b.b.contents) + row0 * layout_.kv_stride;
}

size_t Runner::stash_bytes() const {
    const Slot& s = cur();
    if (!s.snap) return 0;
    return backend::snap_total_bytes(0, (size_t)s.snap_pos * layout_.kv_row(), 0);
}

bool Runner::snap_fits(const backend::HostSnap& in) const {
    return in.commit == 0 && in.parity == 0 && backend::snap_pos_ok(in, max_ctx_) && in.state.empty() &&
           in.kv_size() == (size_t)in.pos * layout_.kv_row() && in.pool.empty();
}

void Runner::unstash(const backend::HostSnap& in) {
    check_idle("unstash");
    if (!snap_fits(in)) throw std::runtime_error("Metal backend: stash of another layout");
    Slot& s = cur();
    const size_t kvb = (size_t)in.pos * layout_.kv_stride;
    const uint8_t* p = in.kv_data();
    for (uint32_t l = 0; l < layout_.n_layer; l++) {
        if (layout_.int8) {
            std::memcpy(s.st.kv_k[l].b.contents, p, 2 * kvb), p += 2 * kvb;
            continue;
        }
        std::memcpy(s.st.kv_k[l].b.contents, p, kvb), p += kvb;
        std::memcpy(s.st.kv_v[l].b.contents, p, kvb), p += kvb;
    }
    s.snap_tokens = in.tokens, s.snap_pos = in.pos, s.snap = true;
    load_state();
}

}  // namespace tona::metal::m3
