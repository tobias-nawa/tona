// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prefill of Qwen4 on Metal: chunks through the prefill kernels in command buffers cut at the long parts, the sizers of
// the attention and indexer slices, and the retry of a chunk after a buffer macOS cancelled
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "backends/metal/models/qwen4exp/runner.h"
#include "base/env.h"
#include "core/host_logits.h"
#include "models/qwen4exp/ple.h"

namespace tona::metal {

namespace {

constexpr int NLL_ROWS = 64;  // prefill tokens per LM head slice: 64 × vocab floats (64 MB for 248k)

void finish(id<MTLCommandBuffer> cb) {
    [cb commit], [cb waitUntilCompleted];
    if (cb.error) throw std::runtime_error(std::string("Metal: pass failed: ") + cb.error.description.UTF8String);
}

}  // namespace

// Parts of a prefill layer that start a command buffer of their own, and its kind (see by_layer). Every long part is
// cut out: at 2048 tokens the mixer, the attention with its projection and the experts each took 0.4 to 0.8 s in one
// buffer (research/measurements/2026-12-22-mac-qwen4-64k-prefill-stall.md). Buffers of one queue run in commit order,
// so the cuts change no result.
int Runner::prefill_cut(const char* name) {
    static constexpr struct {
        const char* name;
        int kind;
    } cuts[] = {{"attend", 1},  {"select", 4},  {"experts", 2},   {"experts_down", 2},
                {"dn_proj", 0}, {"dn_scan", 0}, {"attn_proj", 0}, {"router", 0}};
    for (const auto& c : cuts)
        if (std::strcmp(name, c.name) == 0) return c.kind;
    return -1;
}

// One command buffer for the inputs and the embedding, the parts of every layer (prefill_cut), one for the end;
// committed together, waited on once. Each must stay at most 0.5 s (engine/backends/metal/AGENTS.md): a longer one is
// reported once on stderr; TONA_METAL_CB_LOG=1 prints the longest of every chunk and the GPU time by kind of command
// buffer.
void Runner::by_layer(SeqState& st, const PassIn& in) {
    const uint32_t layers = pass_.layers();
    std::vector<id<MTLCommandBuffer>> cbs;
    // per command buffer: 0 the start of a layer (mixer), 1 attention, 2 experts, 3 the ends, 4 the indexer's select
    std::vector<int> kinds;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    int kind = 0;
    const double t_enter = GpuGaps::now();
    double t_first = 0;
    CbDrainGuard drain;
    pass_.attend_slices.clear(), pass_.select_slices.clear();
    std::vector<size_t> part_end;  // cbs.size() after each part: the queue reaches at most 3 layers ahead
    bool stopped = false;
    // The long parts of a layer start a command buffer of their own: each attention and select slice and the experts
    {
        ComputeEncoderGuard enc_guard{enc};
        PassSplitGuard guard{pass_.split, [&](const char* name) {
                                 if (std::strcmp(name, "cold") == 0) {
                                     enc_guard.end(), cbs.push_back(cb), kinds.push_back(kind);
                                     enc = cold_stop(cb, nil, in.nb), kind = 2, drain.disarm();
                                     return enc;
                                 }
                                 const int next = prefill_cut(name);
                                 if (next < 0) return enc;
                                 enc_guard.end(), [cb commit], drain.track(cb), cbs.push_back(cb),
                                     kinds.push_back(kind);
                                 kind = next;
                                 cb = prefill_cb();
                                 enc = [cb computeCommandEncoder];
                                 if (cb_log_) enc.label = @(name);
                                 return enc;
                             }};
        for (uint32_t part = 0; part < layers + 2; part++) {
            stopped = stop_before(part, cbs, part_end);
            if (stopped) break;
            cb = prefill_cb();
            enc = [cb computeCommandEncoder];
            if (cb_log_) enc.label = [NSString stringWithFormat:@"layer %u", part];
            kind = part == 0 || part > layers ? 3 : 0;
            if (part == 0)
                pass_.begin(enc, in);
            else if (part <= layers)
                pass_.layer(enc, st, in, part - 1);
            else
                pass_.finish(enc, st, in);
            enc_guard.end(), [cb commit], drain.track(cb), cbs.push_back(cb), kinds.push_back(kind);
            part_end.push_back(cbs.size());
            if (part == 0) t_first = GpuGaps::now();
        }
    }
    if (stopped) {
        for (id<MTLCommandBuffer> c : cbs) [c waitUntilCompleted];
        drain.disarm();
        throw backend::PrefillAborted();  // chunk_with_retry restores the chunk's start
    }
    wait_chunk(cbs, kinds, in.nb, {t_enter, t_first, GpuGaps::now()});
    drain.disarm();
}

// An abort stops at a layer boundary instead of after the chunk (17 s at 43K): wait for the part 3 back, so the GPU
// still has work queued, then ask
bool Runner::stop_before(uint32_t part, const std::vector<id<MTLCommandBuffer>>& cbs,
                         const std::vector<size_t>& part_end) const {
    if (part < 3 || !abort_) return false;
    [cbs[part_end[part - 3] - 1] waitUntilCompleted];
    return aborted();
}

// With TONA_METAL_CB_LOG every prefill buffer reports its encoders' state on an error (labels: the part names)
id<MTLCommandBuffer> Runner::prefill_cb() const {
    if (!cb_log_) return [dev_.queue() commandBuffer];
    MTLCommandBufferDescriptor* desc = [MTLCommandBufferDescriptor new];
    desc.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
    return [dev_.queue() commandBufferWithDescriptor:desc];
}

// The encoders of a failed buffer that faulted or were running when it was cancelled
std::string Runner::faulted_encoders(NSError* error) {
    std::string out;
    NSArray<id<MTLCommandBufferEncoderInfo>>* infos = error.userInfo[MTLCommandBufferEncoderInfoErrorKey];
    for (id<MTLCommandBufferEncoderInfo> e in infos) {
        const MTLCommandEncoderErrorState st = e.errorState;
        if (st != MTLCommandEncoderErrorStateFaulted && st != MTLCommandEncoderErrorStateAffected) continue;
        out += std::string(out.empty() ? "" : ", ") + (e.label ? e.label.UTF8String : "?") +
               (st == MTLCommandEncoderErrorStateFaulted ? " (faulted)" : " (affected)");
    }
    return out.empty() ? "unknown" : out;
}

// The sizer of a command buffer kind (attention 1, select 4) and the slice of its next buffer; nullptr for the others
AttnSliceSizer* Runner::slice_of(int kind, size_t (&next)[2], Pass::SliceRec& rec) {
    std::vector<Pass::SliceRec>& v = kind == 1 ? pass_.attend_slices : pass_.select_slices;
    size_t& i = next[kind == 1 ? 0 : 1];
    if ((kind != 1 && kind != 4) || i >= v.size()) return nullptr;
    rec = v[i++];
    return kind == 1 ? &pass_.attn_sizer() : &pass_.select_sizer();
}

// GPU times of a chunk's command buffers, by kind (see by_layer)
struct Runner::ChunkStats {
    double longest = 0, idle = 0, gap = 0, prev_end = 0, by_kind[5] = {}, max_kind[5] = {};
    void add(id<MTLCommandBuffer> cb, int kind) {
        const double dur = cb.GPUEndTime - cb.GPUStartTime;
        longest = std::max(longest, dur);
        by_kind[kind] += dur, max_kind[kind] = std::max(max_kind[kind], dur);
        if (prev_end > 0)
            idle += std::max(0.0, cb.GPUStartTime - prev_end), gap = std::max(gap, cb.GPUStartTime - prev_end);
        prev_end = cb.GPUEndTime;
    }
};

// A test cancel (TONA_METAL_TEST_CANCEL) for the next buffer of this kind in this chunk
bool Runner::test_cancel(int kind) {
    if (kind != test_cancel_.kind || chunk_index_ != test_cancel_.chunk || test_cancel_.left <= 0) return false;
    test_cancel_.left--;
    return true;
}

// What a cancelled buffer was: its part, GPU time, tokens and position, and the reason
std::string Runner::cancel_text(id<MTLCommandBuffer> cb, int kind, bool injected, const Pass::SliceRec* rec,
                                int nb) const {
    // the caller passes a buffer with an error or an injected cancel; the fallback only keeps a nil text out of
    // std::string
    const char* text = injected ? "TONA_METAL_TEST_CANCEL" : cb.error.description.UTF8String;
    std::string why = text ? text : "unknown error";
    if (cb_log_ && !injected) why += ", running: " + faulted_encoders(cb.error);
    const char* part = kind == 4 ? "indexer" : kind == 1 ? "attention" : "layer";
    return std::string(part) + " command buffer (" + std::to_string((int)((cb.GPUEndTime - cb.GPUStartTime) * 1e3)) +
           " ms GPU) of " + std::to_string(rec ? rec->tok : (uint32_t)nb) + " tokens at position " +
           std::to_string(rec ? rec->pos : (uint64_t)fw_.pos) + ": " + why;
}

void Runner::log_chunk(const ChunkStats& k, const std::vector<id<MTLCommandBuffer>>& cbs, int nb, const ChunkTimes& t) {
    std::fprintf(stderr,
                 "Metal: prefill chunk of %d tokens, %zu command buffers, longest %.0f ms, GPU idle between them "
                 "%.2f ms (longest %.2f); GPU ms: layer starts %.1f, indexer %.1f, attention %.1f, experts %.1f, "
                 "ends %.1f (longest: starts %.0f, indexer %.0f, attention %.0f, experts %.0f); host: encoding "
                 "%.1f ms, first committed %.1f ms, until it starts %.1f ms, after the last ends %.1f ms\n",
                 nb, cbs.size(), k.longest * 1e3, k.idle * 1e3, k.gap * 1e3, k.by_kind[0] * 1e3, k.by_kind[4] * 1e3,
                 k.by_kind[1] * 1e3, k.by_kind[2] * 1e3, k.by_kind[3] * 1e3, k.max_kind[0] * 1e3, k.max_kind[4] * 1e3,
                 k.max_kind[1] * 1e3, k.max_kind[2] * 1e3, (t.encoded - t.enter) * 1e3, (t.first - t.enter) * 1e3,
                 (cbs.front().GPUStartTime - t.first) * 1e3, (GpuGaps::now() - k.prev_end) * 1e3);
}

// A slice's sizer learns from its GPU time; TONA_METAL_CB_LOG=2 prints it
void Runner::learn_slice(AttnSliceSizer& sizer, const Pass::SliceRec& rec, id<MTLCommandBuffer> cb, int kind) const {
    const double gpu = cb.GPUEndTime - cb.GPUStartTime;
    if (cb_slices_)
        std::fprintf(stderr, "Metal: %s slice of %u tokens at %llu: %.1f ms GPU, sizer %.3e s per token and position\n",
                     kind == 1 ? "attention" : "indexer", rec.tok, (unsigned long long)rec.pos, gpu * 1e3,
                     sizer.rate());
    if (gpu > 0) sizer.observe(rec.pos, rec.tok, gpu);
}

// Waits on a prefill chunk's command buffers: the sizers learn from each slice's GPU time; the 0.5 s check and
// TONA_METAL_CB_LOG. A buffer macOS cancelled shrinks its sizer, then PrefillCancelled goes up to chunk_with_retry.
void Runner::wait_chunk(const std::vector<id<MTLCommandBuffer>>& cbs, const std::vector<int>& kinds, int nb,
                        const ChunkTimes& t) {
    ChunkStats k;
    size_t next[2] = {};
    std::string err;
    for (size_t c = 0; c < cbs.size(); c++) {
        id<MTLCommandBuffer> cb = cbs[c];
        [cb waitUntilCompleted];
        Pass::SliceRec rec{};
        AttnSliceSizer* sizer = slice_of(kinds[c], next, rec);
        if (!err.empty()) continue;
        const bool injected = test_cancel(kinds[c]);
        if (cb.error || injected) {
            if (sizer) sizer->failed(rec.pos, rec.tok, cb.GPUEndTime - cb.GPUStartTime);
            err = cancel_text(cb, kinds[c], injected, sizer ? &rec : nullptr, nb);
            continue;
        }
        k.add(cb, kinds[c]);
        if (sizer) learn_slice(*sizer, rec, cb, kinds[c]);
    }
    if (!err.empty()) throw PrefillCancelled("Metal: prefill command buffer cancelled (" + err + ")");
    if (cb_log_) log_chunk(k, cbs, nb, t);
    if (k.longest > 0.5 && !slow_cb_warned_) {
        slow_cb_warned_ = true;
        std::fprintf(stderr, "Metal: a prefill command buffer took %.0f ms, over the 0.5 s limit\n", k.longest * 1e3);
    }
}

// A pause between two tries of a chunk that a cancelled request ends at once (10 ms steps)
void Runner::pause_unless_aborted(int ms) const {
    for (int t = 0; t < ms && !aborted(); t += 10) std::this_thread::sleep_for(std::chrono::milliseconds(10));
}

// The chunk's passes; after a cancelled command buffer the recurrent state goes back to the chunk's start (the backup
// is free in prefill: check_idle) and the chunk runs again with the shrunk slices, after a pause that doubles. Rows at
// the chunk's positions (K, V, pool, MTP raw keys) are written again; nothing else of the slot changes before the chunk
// succeeds. 6 tries, 3.1 s of pauses in all: a cancel comes by chance under display load (mlx #3267), a run of them
// means the GPU is not ours.
void Runner::chunk_with_retry(Slot& s, const PassIn& in) {
    constexpr int kTries = 6;
    blit(s.st.live, s.st.backup);
    for (int tries = 1;; tries++) {
        try {
            @autoreleasepool {
                if (prof_)
                    profiled(s.st, in);
                else
                    by_layer(s.st, in);
            }
            return;
        } catch (const backend::PrefillAborted&) {
            blit(s.st.backup, s.st.live);  // the slot as at the chunk's start
            throw;
        } catch (const PrefillCancelled& e) {
            if (aborted()) blit(s.st.backup, s.st.live), throw backend::PrefillAborted();
            if (tries == kTries)
                throw std::runtime_error(std::string(e.what()) + ", " + std::to_string(kTries) + " times in a row");
            std::fprintf(stderr, "%s; the chunk at position %lld again (try %d of %d)\n", e.what(), (long long)in.pos,
                         tries + 1, kTries);
            blit(s.st.backup, s.st.live);
            pause_unless_aborted(100 << (tries - 1));
            if (aborted()) throw backend::PrefillAborted();
        }
    }
}

// One chunk through the prefill kernels; then the -log p of its tokens if asked
void Runner::prefill_chunk(Slot& s, const int32_t* tok, int nb, std::vector<float>* nll, size_t at, int64_t total) {
    const double t_chunk = GpuGaps::now();
    const Arena::PassScope arena_pass(arena_);
    std::vector<int32_t> history(s.tokens);
    history.insert(history.end(), tok, tok + nb);
    PassIn in{tok, nb, s.pos, &history, Buf{}, true, nll != nullptr};
    in.next = tok + nb, in.next_nb = (int)std::min<int64_t>(chunk_, total - (int64_t)at - nb);  // tok runs to the end
    in.rope_delta = s.rope_delta, in.image_rows = image_rows_;
    // The target's h before the chunk for its first MTP entry, before the chunk overwrites the residual
    std::vector<float> h0;
    bool stale = false;
    if (const float* h = has_mtp() ? trunk_h(s, s.pos - 1, stale) : nullptr)
        h0.assign(h, h + (size_t)m_.hp().n_hc * m_.hp().d);
    mcount_.stale += stale;
    fw_ = {&s, s.pos, nb};
    chunk_with_retry(s, in);
    note_nans("router logits", s.pos);
    s.tokens.insert(s.tokens.end(), tok, tok + nb);
    s.pos += nb;
    if (image_rows_ && !image_rows_->rope.empty()) s.rope_delta = backend::rope_delta_after(image_rows_->rope, s.pos);
    for (int t0 = 0; nll && t0 < nb && (int64_t)at + t0 + 1 < total; t0 += NLL_ROWS) {
        const int n = (int)std::min<int64_t>({NLL_ROWS, nb - t0, total - 1 - (int64_t)at - t0});
        nll_of(tok + t0 + 1, t0, n, nll->data() + at + t0);  // tok runs on past the chunk to the end of the prompt
    }
    const double t_mtp = GpuGaps::now();
    if (has_mtp()) mtp_prefill(s, tok, nb, h0.empty() ? nullptr : h0.data());  // after nll_of: both use the scratch
    s.hpass_n = 0;
    if (env::flag("TONA_METAL_CB_LOG"))
        std::fprintf(stderr, "Metal: prefill chunk: MTP %.1f ms, whole chunk %.1f ms\n", (GpuGaps::now() - t_mtp) * 1e3,
                     (GpuGaps::now() - t_chunk) * 1e3);
}

// -log p of the next tokens for rows [t0, t0 + n) of the last prefill chunk
void Runner::nll_of(const int32_t* next, int t0, int n, float* out) {
    gaps_.cut();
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

// Read-ahead of the n-gram rows of tok[skip, n), the tokens tok[0, n) following the slot's accepted ones
void Runner::prefetch_after(const Slot& s, const int32_t* tok, int skip, int n) {
    const size_t keep = std::min<size_t>(s.tokens.size(), ple::MAX_NGRAM - 1);  // the n-grams' predecessors
    std::vector<int32_t> seq(s.tokens.end() - (std::ptrdiff_t)keep, s.tokens.end());
    seq.insert(seq.end(), tok, tok + n);
    pass_.prefetch_rows(seq.data(), (int64_t)keep + skip, (int64_t)seq.size());
}

void Runner::prefill(const int32_t* tok, int n, std::vector<float>* nll) {
    check_idle("prefill"), gaps_.cut(), dev_.touch();
    if (nll) nll->assign(n > 1 ? n - 1 : 0, 0.0f);
    Slot& s = cur();
    ensure_slot_kv(s, s.pos + n);
    chunk_index_ = 0;
    // The copy of the next chunk's rows ends with the prefill, on an exception too: nothing writes the spare after
    struct StopAhead {
        Pass& p;
        ~StopAhead() { p.stop_ple_ahead(); }
    } stop_ahead{pass_};
    for (int at = 0; at < n; at += chunk_, chunk_index_++) {
        if (aborted()) throw backend::PrefillAborted();  // at a chunk boundary the slot is consistent as it is
        prefill_chunk(s, tok + at, std::min(chunk_, n - at), nll, at, n);
    }
}

}  // namespace tona::metal
