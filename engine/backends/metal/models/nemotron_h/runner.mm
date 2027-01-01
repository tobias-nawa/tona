// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/nemotron_h/runner.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/metal/slot_kv.h"
#include "backends/metal/stop_queue.h"
#include "backends/metal/switches.h"
#include "base/nan_guard.h"
#include "core/host_logits.h"
#include "core/memory/snap_layout.h"

namespace tona::metal::nh {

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

Layout layout_of(const NemotronHMoeModel& m, bool kv_fp16, bool kv8) {
    const NemotronHparams& h = m.hp();
    const Mamba2Dims D = h.mamba2();
    const uint64_t elem = kv_fp16 ? 2 : 4;
    Layout l;
    for (const NemotronLayer& L : m.layers()) {
        if (L.kind == BoltBlockKind::Attention) {
            // One stash row holds every attention layer at the same width
            // an int8 plane: hd values and hd / 32 f32 scales per KV head (kernels/kv_q8.metal)
            const uint64_t kv = kv8 ? (uint64_t)L.n_kv * h.head_dim * 9 / 8 : (uint64_t)L.n_kv * h.head_dim * elem;
            if (l.kv && l.kv != kv)
                throw std::runtime_error("Metal: nemotron_h attention layers of different KV widths");
            l.kv = kv;
            l.n_attn++;
            l.kv_format = kv8 ? "Int8" : kv_fp16 ? "F16" : "F32";
        } else if (L.kind == BoltBlockKind::Mamba2) {
            l.recurrent += (D.inner * D.state + (D.conv - 1) * D.conv_dim()) * 4;
        }
    }
    return l;
}

}  // namespace

Runner::Runner(Device& dev, Weights& w, const NemotronHMoeModel& m, const RunnerCfg& cfg)
    : dev_(dev),
      pass_(dev, w, m, cfg.max_ctx, cfg.chunk),
      layout_(layout_of(m, pass_.kv_fp16(), pass_.kv_q8())),
      max_ctx_(cfg.max_ctx),
      vocab_(m.hp().vocab),
      d_model_(m.hp().d),
      chunk_(cfg.chunk),
      batch_multi_(batch_multi_from_env()),
      fast_rollback_(fast_rollback_from_env()),
      lilicorr_cpu_(env::flag("TONA_LILICORR_CPU")) {
    logits_ = dev.floats((uint64_t)BMAX * backend::SMAX * vocab_);
    if (cfg.drafter) {
        w.add(*cfg.drafter);
        dflash_ = std::make_unique<DFlashPass>(dev, w, *cfg.drafter, m, cfg.max_ctx);
        if (dflash_->has_lilicorr()) {
            const LiLiCorrInit init{dflash_->n_layer(), dflash_->block_size(), dflash_->eps()};
            lilicorr_ = std::make_unique<LiLiCorrPass>(dev, w, dflash_->binder(), *cfg.drafter, m, init);
        }
        dflash_->finalize_binding();
        if (!cfg.feat_layers.empty() && cfg.feat_layers.size() != dflash_->target_layers().size())
            throw std::runtime_error("Metal: DFlash feat_layers count does not match drafter target_layers");
        const std::vector<int64_t>& fl = cfg.feat_layers.empty() ? dflash_->target_layers() : cfg.feat_layers;
        const int cap = std::max(cfg.chunk, BMAX);
        const int tap_cap = dflash_->swa() > 0 ? (int)std::min<int64_t>(cap, dflash_->swa()) : cap;
        pass_.enable_feat_tap(fl, tap_cap);
    }
    for (int i = 0; i < cfg.seqs; i++) slots_.push_back(std::make_unique<Slot>());
    life_.init(cfg.seqs);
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

bool Runner::set_image_rows(const backend::ImageRows* rows) {
    if (rows && rows->width != static_cast<int>(d_model_)) return false;
    image_rows_ = rows;
    return true;
}

const float* Runner::draft_anchor() const {
    if (!dflash_ || cur().pos <= 0) return nullptr;
    return dflash_->anchor(cur().dflash, cur().pos - 1);
}

// A decode pass is short (tens of ms): one command buffer
void Runner::run(Slot& s, const int32_t* tok, int nb, const Buf& logits, bool backup) {
    const bool split = backup && fast_rollback_;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        if (backup && !split) blit_all(cb, s.st.live, s.st.backup);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ComputeEncoderGuard enc_guard{enc};
        PassIn in{};
        in.tokens = tok, in.nb = nb, in.pos = s.pos, in.logits = logits, in.split_backup = split,
        in.image_rows = image_rows_;
        if (dflash_) in.feat_out = s.dflash.feat_keep, in.feat_t0 = 0, in.feat_n = nb;
        pass_.begin(enc, in);
        for (uint32_t l = 0; l < pass_.layers(); l++) pass_.layer(enc, s.st, in, l);
        pass_.finish(enc, in);
        enc_guard.end();
        finish(cb);
    }
    if (split) std::swap(s.st.live, s.st.backup);
    const uint32_t n = pass_.router_nans();
    nans_ += n;
    nan::report("router logits", n, "position " + std::to_string(s.pos));
}

void Runner::run_batch(const int* slots, const int* n, int k, const int32_t* tok, bool backup) {
    BatchSlot batch[backend::SMAX];
    int total = 0;
    for (int i = 0; i < k; i++) {
        Slot& s = *slots_[slots[i]];
        batch[i] = {&s.st, s.pos, total, n[i]};
        total += n[i];
    }
    const bool split = backup && fast_rollback_;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        if (backup && !split)
            for (int i = 0; i < k; i++)
                if (n[i] > 1) blit_all(cb, batch[i].st->live, batch[i].st->backup);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ComputeEncoderGuard enc_guard{enc};
        PassIn in{};
        in.tokens = tok, in.nb = total, in.logits = logits_, in.batch = batch, in.n_batch = k, in.split_backup = split,
        in.image_rows = image_rows_;
        if (dflash_) in.feat_t0 = 0, in.feat_n = total;
        pass_.begin(enc, in);
        for (uint32_t l = 0; l < pass_.layers(); l++) pass_.layer(enc, *batch[0].st, in, l);
        pass_.finish(enc, in);
        if (dflash_) {
            const uint32_t frow = pass_.n_feat() * pass_.d_model();
            for (int i = 0; i < k; i++)
                pass_.copy_floats(enc, pass_.feat_buf().at((uint64_t)batch[i].row0 * frow * 4),
                                  slots_[slots[i]]->dflash.feat_keep, (uint32_t)batch[i].nb * frow);
        }
        enc_guard.end();
        finish(cb);
    }
    if (split)
        for (int i = 0; i < k; i++)
            if (n[i] > 1) std::swap(batch[i].st->live, batch[i].st->backup);
    for (int i = 0; i < k; i++) slots_[slots[i]]->pass.assign(tok + batch[i].row0, tok + batch[i].row0 + n[i]);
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

// m < nb: the recurrent state from the backup and conv and scan of the m tokens from the kept in_proj rows (as the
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
            pass_.replay_ssm(enc, s.st, m);
            enc_guard.end();
            finish(cb);
        }
    }
    s.tokens.insert(s.tokens.end(), s.pass.begin(), s.pass.begin() + m);
    s.pos += m;
    s.pass.clear();
}

// A command buffer per part: the embedding, each layer up to its attention slices and its routed experts, the end;
// a prefill layer of 512 tokens stays near 0.1 s (metal/AGENTS.md: every command buffer at most 0.5 s). Buffer k + 1
// is committed only after k finished and no stop was asked (stop_queue.h); false: stopped, the layers that ran
// advanced the recurrent state, which the caller puts back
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
        PassSplitGuard guard{pass_.split, [&](const char* name) {
                                 enc_guard.end();
                                 if (q.submit(cb, 1)) timed.push_back({cur_pos, cur_tok});
                                 const bool is_att = std::strcmp(name, kAttend) == 0;
                                 cur_pos = is_att ? pass_.attend_pos : 0;
                                 cur_tok = is_att ? pass_.attend_tok : 0;
                                 cb = [dev_.queue() commandBuffer];
                                 return enc = [cb computeCommandEncoder];
                             }};
        const uint32_t layers = pass_.layers();
        for (uint32_t part = 0; part < layers + 2 && !q.stopped(); part++) {
            cb = [dev_.queue() commandBuffer];
            enc = [cb computeCommandEncoder];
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

void Runner::prefill_chunk(Slot& s, const PrefillChunk& c) {
    const int64_t p0 = s.pos, tap_from = std::max(p0, c.win0);
    const int feat_n = dflash_ && tap_from < p0 + c.nb ? (int)(p0 + c.nb - tap_from) : 0;
    PassIn in{};
    in.tokens = c.tok, in.nb = c.nb, in.pos = p0, in.prefill = true, in.image_rows = image_rows_;
    if (feat_n > 0) in.feat_t0 = (int)(tap_from - p0), in.feat_n = feat_n;
    @autoreleasepool {
        // The backup holds no pass during a prompt (check_idle): it keeps the recurrent state of the chunk's start, so
        // a stop inside the chunk leaves the slot as a prompt that ended there; K and V rows behind pos are not read
        id<MTLCommandBuffer> keep = [dev_.queue() commandBuffer];
        blit_all(keep, s.st.live, s.st.backup);
        finish(keep);
        if (!by_layer(s.st, in)) {
            id<MTLCommandBuffer> back = [dev_.queue() commandBuffer];
            blit_all(back, s.st.backup, s.st.live);
            finish(back);
            throw backend::PrefillAborted();
        }
        if (feat_n > 0) {
            id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ComputeEncoderGuard enc_guard{enc};
            dflash_->inject(enc, s.dflash, {pass_.feat_buf(), tap_from, feat_n, true});
            enc_guard.end();
            finish(cb);
        }
    }
    const uint32_t n = pass_.router_nans();
    nans_ += n;
    nan::report("router logits", n, "position " + std::to_string(s.pos));
    s.tokens.insert(s.tokens.end(), c.tok, c.tok + c.nb);
    s.pos += c.nb;
    for (int t0 = 0; c.nll && t0 < c.nb && (int64_t)c.at + t0 + 1 < c.total; t0 += NLL_ROWS) {
        const int k = (int)std::min<int64_t>({NLL_ROWS, c.nb - t0, c.total - 1 - (int64_t)c.at - t0});
        // c.tok runs on past the chunk to the end of the prompt
        nll_of(c.tok + t0 + 1, t0, k, c.nll->data() + c.at + t0);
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
    const int64_t end = s.pos + n;
    const int64_t win0 = dflash_ ? (dflash_->swa() > 0 ? std::max<int64_t>(s.pos, end - dflash_->swa()) : s.pos) : end;
    for (int at = 0; at < n; at += chunk_) {
        if (aborted()) throw backend::PrefillAborted();  // between chunks nothing is in flight
        prefill_chunk(s, {tok + at, std::min(chunk_, n - at), nll, (size_t)at, n, win0});
    }
}

void Runner::draft(int m, const float* emb, int nb) {
    if (!dflash_) throw std::runtime_error("Metal backend (nemotron_h_moe): no DFlash drafter loaded");
    check_idle("draft");
    dev_.touch();
    if (!emb) nb = 0;
    if (m == 0 && nb == 0) return;
    Slot& s = cur();
    if (m < 0 || m > BMAX || m > s.pos) throw std::logic_error("Metal DFlash: invalid commit count m");
    const bool run_lc = nb > 0 && lilicorr_ && !lilicorr_cpu_;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ComputeEncoderGuard enc_guard{enc};
        if (m > 0) dflash_->inject(enc, s.dflash, {s.dflash.feat_keep, s.pos - m, m, false});
        if (nb > 0) {
            dflash_->forward(enc, s.dflash, {emb, s.pos, nb, pass_.lm_head_mat()});
            if (run_lc) {
                if (s.pos <= 0) throw std::logic_error("Metal LiLiCorr: anchor unavailable at pos 0");
                lilicorr_->encode(enc, {dflash_->logits_buf(), dflash_->hidden_buf(),
                                        dflash_->anchor_buf(s.dflash, s.pos - 1), pass_.tok_emb_mat()});
            }
        }
        enc_guard.end();
        finish(cb);
    }
    if (run_lc) lilicorr_->finish();
    lc_valid_ = run_lc;
}

void Runner::reset() {
    Slot& s = cur();
    for (Recurrent* r : {&s.st.live, &s.st.backup, &s.st.saved})
        for (const Buf& b : buffers(*r)) std::memset(b.b.contents, 0, b.b.length);
    if (dflash_) dflash_->reset_slot(s.dflash);
    s.tokens.clear(), s.pass.clear(), s.snap_tokens.clear();
    s.pos = s.snap_pos = 0;
    s.snap = false;
    lc_valid_ = false;
    pass_.shrink_kv(s.st, first_cells(cur_));
}

// The save point keeps the recurrent part and the DFlash ring: K and V rows before the position are never written again
void Runner::save_state() {
    check_idle("save_state");
    Slot& s = cur();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        blit_all(cb, s.st.live, s.st.saved);
        if (dflash_) dflash_->save_slot(cb, s.dflash);
        finish(cb);
    }
    s.snap_pos = s.pos, s.snap_tokens = s.tokens, s.snap = true;
}

void Runner::load_state() {
    Slot& s = cur();
    if (!s.snap || !s.pass.empty())
        throw std::runtime_error("Metal backend: load_state without a save point or before commit");
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        blit_all(cb, s.st.saved, s.st.live);
        if (dflash_) dflash_->load_slot(cb, s.dflash);
        finish(cb);
    }
    s.pos = s.snap_pos, s.tokens = s.snap_tokens;
    lc_valid_ = false;
}

// The save point's recurrent part, optional DFlash ring, and the first pos rows of K and V into RAM
void Runner::stash(backend::HostSnap& out) const {
    stash_head(out);
    const Slot& s = cur();
    const uint64_t kvb = s.snap_pos * layout_.kv;
    out.kv.resize((uint64_t)layout_.n_attn * 2 * kvb);
    uint8_t* k = out.kv.data();
    for (uint32_t i = 0; i < layout_.n_attn; i++) {
        std::memcpy(k, s.st.kv_k[i].b.contents, kvb), k += kvb;
        std::memcpy(k, s.st.kv_v[i].b.contents, kvb), k += kvb;
    }
}

// stash() without the K and V rows: the recurrent part, the DFlash ring and the tokens
void Runner::stash_head(backend::HostSnap& out) const {
    const Slot& s = cur();
    if (!s.snap) throw std::runtime_error("Metal backend: stash without a save point");
    out.state.resize(layout_.recurrent + 4);
    uint8_t* p = out.state.data();
    for (const Buf& b : buffers(s.st.saved)) std::memcpy(p, b.b.contents, b.b.length), p += b.b.length;
    std::memset(p, 0, 4);
    out.kv.clear(), out.pool.clear();
    if (dflash_) {
        out.dring.resize(dflash_->dring_bytes());
        dflash_->stash_slot(s.dflash, out.dring.data());
    } else {
        out.dring.clear();
    }
    out.tokens = s.snap_tokens, out.pos = s.snap_pos, out.commit = 0, out.parity = 0;
}

// Row `row0` of plane `plane` (2i is K, 2i + 1 is V of attention layer i), where it lies in shared memory
const uint8_t* Runner::stash_kv_rows(size_t plane, size_t row0) const {
    const Slot& s = cur();
    const Buf& b = plane % 2 == 0 ? s.st.kv_k[plane / 2] : s.st.kv_v[plane / 2];
    return static_cast<const uint8_t*>(b.b.contents) + row0 * layout_.kv;
}

size_t Runner::stash_bytes() const {
    const Slot& s = cur();
    return s.snap ? backend::snap_total_bytes(layout_.recurrent + 4 + dring_bytes(), s.snap_pos * layout_.kv_row(), 0)
                  : 0;
}

bool Runner::snap_fits(const backend::HostSnap& in) const {
    if (!in.dring.empty() && in.dring.size() != dring_bytes()) return false;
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
    if (dflash_ && !in.dring.empty()) dflash_->unstash_slot(s.dflash, in.dring.data());
    s.snap_tokens = in.tokens, s.snap_pos = in.pos, s.snap = true;
    load_state();
}

}  // namespace tona::metal::nh
