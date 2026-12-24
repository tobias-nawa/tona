// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/granite_docling/runner.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "core/host_logits.h"
#include "core/memory/snap_layout.h"
#include "gguf/quant.h"

namespace tona::metal::gd {

namespace {

constexpr int NLL_ROWS = 64;

void finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error)
        throw std::runtime_error(std::string("Metal (granite_docling): pass failed: ") +
                                 cb.error.description.UTF8String);
}

Layout layout_of(const GraniteDoclingHparams& h, const Pass& pass) {
    Layout l;
    l.n_layer = h.n_layer;
    l.kv_stride = static_cast<uint64_t>(h.n_head_kv) * h.head_dim * (pass.kv_fp16() ? 2u : 4u);
    l.kv_format = pass.kv_fp16() ? "F16" : "F32";
    return l;
}

std::vector<float> build_vision_embeds(const GraniteDoclingModel& m, const GraniteDoclingHparams& h,
                                       const std::vector<int32_t>& tokens, const GraniteDoclingVisionOutput* vision,
                                       std::vector<int32_t>& img_slots) {
    const size_t seq = tokens.size();
    std::vector<float> emb(seq * h.d, 0.0f);
    img_slots.assign(seq, -1);
    uint32_t img_cursor = 0;
    const TensorInfo& te = *m.tok_embd();
    for (size_t s = 0; s < seq; ++s) {
        float* dst = emb.data() + s * h.d;
        if (vision && tokens[s] == h.image_token_id) {
            if (img_cursor >= vision->n_tokens)
                throw std::runtime_error("Metal (granite_docling): more image tokens than vision features");
            std::memcpy(dst, vision->image_features.data() + static_cast<size_t>(img_cursor) * h.d,
                        h.d * sizeof(float));
            img_slots[s] = static_cast<int32_t>(img_cursor++);
        } else {
            if (tokens[s] < 0 || tokens[s] >= static_cast<int32_t>(h.vocab))
                throw std::runtime_error("Metal (granite_docling): token outside vocabulary");
            dequantize_rows(te.type, te.data, tokens[s], 1, h.d, dst);
        }
    }
    if (vision && img_cursor != vision->n_tokens)
        throw std::runtime_error("Metal (granite_docling): image token count does not match vision features");
    return emb;
}

}  // namespace

Runner::Runner(Device& dev, Weights& w, const GraniteDoclingModel& m, int64_t max_ctx, int seqs, int chunk)
    : dev_(dev),
      m_(m),
      h_(m.hp()),
      pass_(dev, w, m, max_ctx, chunk),
      layout_(layout_of(m.hp(), pass_)),
      max_ctx_(max_ctx),
      vocab_(m.hp().vocab),
      chunk_(chunk) {
    logits_ = dev.floats(static_cast<uint64_t>(BMAX) * backend::SMAX * vocab_);
    if (m.has_vision_weights()) vision_ = std::make_unique<VisionForward>(dev, m.vision_weights(), h_.vision);
    for (int i = 0; i < seqs; ++i) {
        slots_.push_back(std::make_unique<Slot>());
        slots_.back()->st = pass_.make_state();
    }
}

void Runner::check_idle(const char* what) const {
    if (!cur().pass.empty())
        throw std::logic_error(std::string("Metal backend (granite_docling): ") + what + " before commit");
}

void Runner::use(int s) {
    if (s < 0 || s >= seqs()) throw std::out_of_range("Metal backend (granite_docling): no slot " + std::to_string(s));
    cur_ = s;
}

bool Runner::set_image_rows(const backend::ImageRows* rows) {
    if (rows != nullptr && rows->width != static_cast<int>(h_.d))
        throw std::invalid_argument("Metal backend (granite_docling): image row width mismatch");
    image_rows_ = rows;
    return true;
}

GraniteDoclingVisionOutput Runner::encode_vision(const VisionTileInput& in) {
    if (!vision_) throw std::runtime_error("Metal backend (granite_docling): model has no vision weights");
    dev_.touch();
    return vision_->encode(in);
}

void Runner::run(Slot& s, const int32_t* tok, int nb, const Buf& logits) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        ComputeEncoderGuard enc_guard{enc, &pass_.concurrent, true};
        PassIn in{};
        in.tokens = tok;
        in.nb = nb;
        in.pos = s.pos;
        in.logits = logits;
        in.image_rows = image_rows_;
        pass_.begin(enc, in);
        for (uint32_t l = 0; l < pass_.layers(); ++l) pass_.layer(enc, s.st, in, l);
        pass_.finish(enc, in);
        enc_guard.end();
        finish(cb);
    }
}

void Runner::run_batch(const int* slots, const int* n, int k, const int32_t* tok) {
    BatchSlot batch[backend::SMAX];
    int total = 0;
    for (int i = 0; i < k; ++i) {
        Slot& s = *slots_[slots[i]];
        batch[i] = {&s.st, s.pos, total, n[i]};
        total += n[i];
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        ComputeEncoderGuard enc_guard{enc, &pass_.concurrent, true};
        PassIn in{};
        in.tokens = tok;
        in.nb = total;
        in.logits = logits_;
        in.batch = batch;
        in.n_batch = k;
        in.image_rows = image_rows_;
        pass_.begin(enc, in);
        for (uint32_t l = 0; l < pass_.layers(); ++l) pass_.layer(enc, *batch[0].st, in, l);
        pass_.finish(enc, in);
        enc_guard.end();
        finish(cb);
    }
    for (int i = 0; i < k; ++i) slots_[slots[i]]->pass.assign(tok + batch[i].row0, tok + batch[i].row0 + n[i]);
}

const float* Runner::forward(const int* slots, const int* n, int k, const int32_t* tok) {
    dev_.touch();
    if (k < 1 || k > seqs())
        throw std::logic_error("Metal backend (granite_docling): forward over no or too many slots");
    int total = 0;
    for (int i = 0; i < k; ++i) {
        if (!at(slots[i]).pass.empty())
            throw std::logic_error("Metal backend (granite_docling): forward without commit");
        if (n[i] < 1 || n[i] > BMAX) throw std::logic_error("Metal backend (granite_docling): pass width outside 1..8");
        total += n[i];
    }
    if (batch_multi_ && k > 1 && total <= BMAX) {
        run_batch(slots, n, k, tok);
        return logits_.f32();
    }
    uint64_t row = 0;
    for (int i = 0; i < k; ++i) {
        Slot& s = *slots_[slots[i]];
        run(s, tok, n[i], logits_.at(row * vocab_ * 4));
        s.pass.assign(tok, tok + n[i]);
        tok += n[i];
        row += n[i];
    }
    return logits_.f32();
}

void Runner::commit(int m) {
    Slot& s = cur();
    const int nb = static_cast<int>(s.pass.size());
    if (m < 1 || m > nb) throw std::logic_error("Metal backend (granite_docling): commit outside 1..nb");
    s.tokens.insert(s.tokens.end(), s.pass.begin(), s.pass.begin() + m);
    s.pos += m;
    s.pass.clear();
}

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
                                 const bool is_att = std::strcmp(name, "attend") == 0;
                                 cur_pos = is_att ? pass_.attend_pos : 0;
                                 cur_tok = is_att ? pass_.attend_tok : 0;
                                 cb = [dev_.queue() commandBuffer];
                                 return enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                             },
                             &pass_.concurrent, true};
        const uint32_t layers = pass_.layers();
        for (uint32_t part = 0; part < layers + 2; ++part) {
            cb = [dev_.queue() commandBuffer];
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            cur_pos = 0;
            cur_tok = 0;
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
            throw std::runtime_error(std::string("Metal (granite_docling): prefill failed: ") +
                                     c.cb.error.description.UTF8String);
        if (c.tok > 0) {
            double sec = c.cb.GPUEndTime - c.cb.GPUStartTime;
            if (sec <= 0.0) sec = c.cb.kernelEndTime - c.cb.kernelStartTime;
            pass_.attn_sizer().observe(c.pos, c.tok, sec);
        }
    }
}

void Runner::nll_of(const int32_t* next, int t0, int n, float* out) {
    if (!head_.b) head_ = dev_.floats(static_cast<uint64_t>(NLL_ROWS) * vocab_);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ComputeEncoderGuard enc_guard{enc};
        pass_.head(enc, t0, n, head_);
        enc_guard.end();
        finish(cb);
    }
    for (int t = 0; t < n; ++t) {
        if (backend::is_virtual_token(next[t])) continue;  // image row: no logit target, keeps the 0 NLL
        out[t] = static_cast<float>(backend::neg_log_p(head_.f32() + static_cast<size_t>(t) * vocab_, vocab_, next[t]));
    }
}

std::vector<float> Runner::head_row(int t0) {
    if (!head_.b) head_ = dev_.floats(static_cast<uint64_t>(NLL_ROWS) * vocab_);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ComputeEncoderGuard enc_guard{enc};
        pass_.head(enc, t0, 1, head_);
        enc_guard.end();
        finish(cb);
    }
    return std::vector<float>(head_.f32(), head_.f32() + vocab_);
}

void Runner::prefill_chunk(Slot& s, const int32_t* tok, int nb, std::vector<float>* nll, size_t at, int64_t total) {
    PassIn in{};
    in.tokens = tok;
    in.nb = nb;
    in.pos = s.pos;
    in.prefill = true;
    in.image_rows = image_rows_;
    @autoreleasepool {
        by_layer(s.st, in);
    }
    s.tokens.insert(s.tokens.end(), tok, tok + nb);
    s.pos += nb;
    for (int t0 = 0; nll && t0 < nb && static_cast<int64_t>(at) + t0 + 1 < total; t0 += NLL_ROWS) {
        const int k =
            static_cast<int>(std::min<int64_t>({NLL_ROWS, nb - t0, total - 1 - static_cast<int64_t>(at) - t0}));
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

std::vector<float> Runner::prefill_vision(const std::vector<int32_t>& tokens,
                                          const GraniteDoclingVisionOutput* vision) {
    check_idle("prefill_vision");
    dev_.touch();
    if (tokens.empty()) throw std::invalid_argument("Metal backend (granite_docling): empty prefill_vision sequence");
    std::vector<int32_t> img_slots;
    const std::vector<float> embeds = build_vision_embeds(m_, h_, tokens, vision, img_slots);
    std::vector<ScopedBuf> ds_owned;
    std::vector<Buf> ds_bufs;
    if (vision && !vision->deepstack.empty()) {
        ds_owned.reserve(vision->deepstack.size());
        ds_bufs.resize(vision->deepstack.size());
        for (size_t l = 0; l < vision->deepstack.size(); ++l) {
            if (vision->deepstack[l].empty()) continue;
            ds_owned.emplace_back(dev_, dev_.floats(vision->deepstack[l].size()));
            ds_bufs[l] = ds_owned.back().get();
            std::memcpy(ds_bufs[l].f32(), vision->deepstack[l].data(), vision->deepstack[l].size() * sizeof(float));
        }
        if (!img_slot_buf_.b) img_slot_buf_ = dev_.floats(static_cast<uint64_t>(pass_.cap()));
    }
    Slot& s = cur();
    const int step_cap = chunk_ > 0 ? chunk_ : BMAX;
    const int n = static_cast<int>(tokens.size());
    int last_nb = 0;
    for (int at = 0; at < n; at += step_cap) {
        const int nb = std::min(step_cap, n - at);
        PassIn in{};
        in.nb = nb;
        in.pos = s.pos;
        in.prefill = (chunk_ > 0);
        in.host_emb = embeds.data() + static_cast<size_t>(at) * h_.d;
        if (!ds_bufs.empty()) {
            std::memcpy(img_slot_buf_.i32(), img_slots.data() + at, static_cast<size_t>(nb) * sizeof(int32_t));
            in.deepstack = &ds_bufs;
            in.img_slot = img_slot_buf_;
        }
        @autoreleasepool {
            by_layer(s.st, in);
        }
        s.tokens.insert(s.tokens.end(), tokens.begin() + at, tokens.begin() + at + nb);
        s.pos += nb;
        last_nb = nb;
    }
    return head_row(last_nb - 1);
}

void Runner::reset() {
    Slot& s = cur();
    s.tokens.clear();
    s.pass.clear();
    s.snap_tokens.clear();
    s.pos = s.snap_pos = 0;
    s.snap = false;
}

void Runner::save_state() {
    check_idle("save_state");
    Slot& s = cur();
    s.snap_pos = s.pos;
    s.snap_tokens = s.tokens;
    s.snap = true;
}

void Runner::load_state() {
    Slot& s = cur();
    if (!s.snap || !s.pass.empty())
        throw std::runtime_error("Metal backend (granite_docling): load_state without save point or before commit");
    s.pos = s.snap_pos;
    s.tokens = s.snap_tokens;
}

void Runner::stash(backend::HostSnap& out) const {
    const Slot& s = cur();
    if (!s.snap) throw std::runtime_error("Metal backend (granite_docling): stash without a save point");
    out.state.clear();
    out.pool.clear();
    const size_t kvb = static_cast<size_t>(s.snap_pos) * layout_.kv_stride;
    out.kv.resize(static_cast<size_t>(layout_.n_layer) * 2 * kvb);
    uint8_t* p = out.kv.data();
    for (uint32_t l = 0; l < layout_.n_layer; ++l) {
        std::memcpy(p, s.st.kv_k[l].b.contents, kvb);
        p += kvb;
        std::memcpy(p, s.st.kv_v[l].b.contents, kvb);
        p += kvb;
    }
    out.tokens = s.snap_tokens;
    out.pos = s.snap_pos;
    out.commit = 0;
    out.parity = 0;
}

size_t Runner::stash_bytes() const {
    const Slot& s = cur();
    if (!s.snap) return 0;
    return backend::snap_total_bytes(0, static_cast<size_t>(s.snap_pos) * layout_.kv_row(), 0);
}

bool Runner::snap_fits(const backend::HostSnap& in) const {
    return in.commit == 0 && in.parity == 0 && backend::snap_pos_ok(in, max_ctx_) && in.state.empty() &&
           in.kv.size() == static_cast<size_t>(in.pos) * layout_.kv_row() && in.pool.empty();
}

void Runner::unstash(const backend::HostSnap& in) {
    check_idle("unstash");
    if (!snap_fits(in)) throw std::runtime_error("Metal backend (granite_docling): stash of another layout");
    Slot& s = cur();
    const size_t kvb = static_cast<size_t>(in.pos) * layout_.kv_stride;
    const uint8_t* p = in.kv.data();
    for (uint32_t l = 0; l < layout_.n_layer; ++l) {
        std::memcpy(s.st.kv_k[l].b.contents, p, kvb);
        p += kvb;
        std::memcpy(s.st.kv_v[l].b.contents, p, kvb);
        p += kvb;
    }
    s.snap_tokens = in.tokens;
    s.snap_pos = in.pos;
    s.snap = true;
    load_state();
}

}  // namespace tona::metal::gd
