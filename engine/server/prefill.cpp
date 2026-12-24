// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prompt processing: pick the best source to continue from, compute the rest, create intermediate checkpoints
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <stdexcept>

#include "base/env.h"
#include "base/nan_guard.h"
#include "base/stall.h"
#include "core/image_rows.h"
#include "core/memory/budget.h"
#include "core/memory/priority.h"
#include "server/cache/disk_load.h"
#include "server/cache/image_tags.h"
#include "server/generator.h"
#include "server/run_split.h"

namespace tona::server {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// p is the start of the prompt or the prompt itself
bool prefix_of(const std::vector<int32_t>& p, const std::vector<int32_t>& prompt) {
    return !p.empty() && p.size() <= prompt.size() && std::equal(p.begin(), p.end(), prompt.begin());
}

bool strict_prefix_of(const std::vector<int32_t>& p, const std::vector<int32_t>& prompt) {
    return p.size() < prompt.size() && std::equal(p.begin(), p.end(), prompt.begin());
}

struct ScopedKeep {
    uint64_t& keep;
    explicit ScopedKeep(uint64_t& k) : keep(k) {}
    ~ScopedKeep() { keep = 0; }
    ScopedKeep(const ScopedKeep&) = delete;
    ScopedKeep& operator=(const ScopedKeep&) = delete;
};

}  // namespace

// Tokens of one slice at least: below it an interrupted warm-up is not worth a checkpoint
size_t Generator::slice_floor() const {
    return pf_slice_ > 0 ? (size_t)pf_slice_ : (size_t)std::max(1, backend_.prefill_chunk());
}

size_t Generator::estimated_new_tokens(const std::vector<int32_t>& prompt, const std::vector<int>& busy,
                                       const std::vector<backend::ImageTag>& images) const {
    size_t best = 0;
    for (const Stashed& e : stash_)
        if (e.tokens().size() > best && prefix_of(e.tokens(), prompt) &&
            image_prefix_ok(e.images(), images, e.tokens().size()) &&
            usable(e.tokens().size(), !e.logits.empty(), prompt))
            best = e.tokens().size();
    for (int s = 0; s < backend_.seqs(); s++) {
        if (std::find(busy.begin(), busy.end(), s) != busy.end() || !backend_.slot_active(s)) continue;
        const auto& snap = backend_.snap_tokens_of(s);
        if (snap.size() > best && prefix_of(snap, prompt) && image_prefix_ok(slot_images_[s], images, snap.size()) &&
            usable(snap.size(), !snap_logits_[s].empty(), prompt))
            best = snap.size();
    }
    if (const std::optional<OnDisk> od = disk_writer_.find_best(prompt, best, images)) best = od->tokens.size();
    return prompt.size() > best ? prompt.size() - best : 0;
}

// Scoped installation of the backend's mid-prefill layer-yield hook (no-op for backends without layer yield)
struct ScopedPrefillYield {
    backend::Backend& be;
    bool active = false;
    ScopedPrefillYield(backend::Backend& b, const std::function<void(double)>& cb, double budget_ms, bool fixed_window,
                       const std::function<double()>& clock_ms)
        : be(b), active(cb && b.supports_prefill_layer_yield()) {
        if (active) be.set_prefill_yield({cb, budget_ms, fixed_window, clock_ms, be.prefill_pause_ms()});
    }
    ~ScopedPrefillYield() {
        if (active) be.set_prefill_yield({});
    }
};

bool use_layer_yield(const backend::Backend& be, bool has_yield, bool has_abort, int pf_slice) {
    return has_yield && !has_abort && pf_slice == 0 && be.supports_prefill_layer_yield();
}

// The first m tokens through the prefill kernels, in slices when other work waits (yield_) or a warm-up may give way
// (abort_); returns how many it computed (fewer only when abort_ stopped it). Slices take about slice_budget_ms_ each
// (SlicePlan): whole kernel chunks, so the chunks are those of one call and the tokens do not change. When the backend
// supports layer-boundary yielding and no fixed slice or warm-up abort is active, the full stretch enters one call so
// layered prefill keeps full chunk size while yielding between layers.
namespace {

// One slice through the backend. A warm-up's abort inside it returns false with the tokens of the chunks the backend
// finished in `done`; a request's abort goes up to the engine, which closes it as cancelled.
bool prefill_slice(backend::Backend& b, const int32_t* ids, size_t k, bool warm, size_t& done) {
    const int64_t p0 = b.pos();
    try {
        b.prefill(ids, (int)k);
        done = k;
        return true;
    } catch (const backend::PrefillAborted&) {
        // A backend that reset the slot lost the warm-up's earlier tokens too: the engine recovers it
        if (!warm || b.pos() < p0) throw;
        done = (size_t)(b.pos() - p0);
        return false;
    }
}

}  // namespace

size_t Generator::prefill_slices(const int32_t* ids, size_t m) {
    const bool slice_tokens = (yield_ || abort_) && !use_layer_yield(backend_, (bool)yield_, (bool)abort_, pf_slice_);
    static const bool dbg = tona::env::flag("TONA_PF_DEBUG");
    SlicePlan plan(slice_budget_ms_, (size_t)std::max(1, backend_.prefill_chunk()), (size_t)std::max(0, pf_slice_));
    const auto now_ms = [&] {
        return slice_clock_ ? slice_clock_()
                            : std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
    };
    const ScopedPrefillYield yield_guard(backend_, yield_, slice_budget_ms_, pf_slice_ > 0, slice_clock_);
    // A warm-up also stops inside a slice; a request's own abort is set by the engine around the whole prefill
    const backend::ScopedPrefillAbort abort_guard(backend_, abort_);
    size_t i = 0;
    while (i < m) {
        const size_t k = slice_tokens ? plan.next(m - i) : (m - i);
        const double t0 = now_ms();
        size_t done = 0;
        if (!prefill_slice(backend_, ids + i, k, (bool)abort_, done)) {
            i += done, aborted_ = true;
            break;
        }
        const double took = now_ms() - t0;
        plan.done(k, took);
        ckpt_policy_.observe_prefill(k, took * 1e-3);
        if (dbg)
            std::fprintf(stderr, "prefill slice: %zu tokens %.0f ms = %.2f tok/ms, next %zu\n", k, took,
                         plan.rate_tok_per_ms(), plan.next(m - i - k));
        i += k;
        if (i < m && yield_) {
            const int s = backend_.slot();
            const double y0 = now_ms();
            // Copy yield_ locally: nested slice-boundary admission saves and clears yield_ on this generator
            const auto cb = yield_;
            // The others get as long as the slice took (even shares); a fixed slice keeps the engine's window
            cb(pf_slice_ > 0 ? 0 : took);
            backend_.use_slot(s);
            if (dbg) std::fprintf(stderr, "prefill yield: others ran %.0f ms\n", now_ms() - y0);
        }
        // A warm-up gives way at a slice boundary
        if (i < m && abort_ && abort_()) {
            aborted_ = true;
            break;
        }
    }
    return i;
}

// Computes the n tokens by split_run: the prefill kernels for the part it names, the rest through forward. Without
// `final` (a checkpoint inside the prompt) everything goes through the prefill and no logits remain: the caller stores
// the state without them. After an interrupted warm-up the state also has no logits: the computed slices are the
// checkpoint, no forward token is added
Generator::RunResult Generator::run_prompt(const int32_t* ids, size_t n, bool final, bool force) {
    const size_t V = m_.dims().vocab;
    static const bool dbg = tona::env::flag("TONA_PF_DEBUG");
    auto t0 = Clock::now();
    auto ms = [&] {
        const double v = ms_since(t0);
        t0 = Clock::now();
        return v;
    };
    // Image rows only go through the prefill kernels: the decode step has no (t, h, w) positions
    const bool image = std::any_of(ids, ids + n, backend::is_virtual_token);
    const RunSplit sp = split_run(n, final, force || image, (size_t)pf_min_, backend_.prefill_chunk() > 0);
    size_t done = 0;
    if (sp.prefill) {
        done = prefill_slices(ids, sp.prefill);
        if (dbg)
            std::fprintf(stderr, "run_prompt: prefill %zu tokens %.1f ms (MTP included: %.1f ms)\n", done, ms(),
                         backend_.stats().mtp_pf_s * 1e3);
        if (done < sp.prefill) return {done, false};
    }
    ids += done;
    for (size_t i = 0; i < sp.forward;) {
        const int nb = (int)std::min<size_t>(4, sp.forward - i);
        const float* lg = backend_.forward(ids + i, nb);
        std::copy(lg + (nb - 1) * V, lg + nb * V, last_logits_.begin());
        backend_.commit(nb);
        if (dfl_)
            backend_.draft(nb, nullptr, 0);
        else if (backend_.has_mtp())
            backend_.mtp_fill(-1);
        i += nb;
    }
    if (dbg) std::fprintf(stderr, "run_prompt: remainder through forward %.1f ms\n", ms());
    return {done + sp.forward, sp.forward > 0};
}

// Candidates: running tokens, checkpoint, stashed conversations; the longest match wins
Generator::Source Generator::find_source(const std::vector<int32_t>& prompt) const {
    Source src;
    // Equal token ids are not enough where images are involved: the state must hold the same image digests
    const std::vector<backend::ImageTag>& held = slot_images_[backend_.slot()];
    if (!backend_.tokens().empty() && strict_prefix_of(backend_.tokens(), prompt) &&
        image_prefix_ok(held, want_images_, backend_.tokens().size()))
        src.pick = 0, src.len = backend_.tokens().size();
    const size_t snap_len = backend_.has_state() ? backend_.snap_tokens().size() : 0;
    if (snap_len > src.len && prefix_of(backend_.snap_tokens(), prompt) &&
        image_prefix_ok(held, want_images_, snap_len) &&
        usable(snap_len, !snap_logits_[backend_.slot()].empty(), prompt))
        src.pick = 1, src.len = snap_len;
    for (size_t i = 0; i < stash_.size(); i++)
        if (stash_[i].tokens().size() > src.len && prefix_of(stash_[i].tokens(), prompt) &&
            image_prefix_ok(stash_[i].images(), want_images_, stash_[i].tokens().size()) &&
            usable(stash_[i].tokens().size(), !stash_[i].logits.empty(), prompt))
            src.pick = 2, src.len = stash_[i].tokens().size(), src.stash = i;
    return src;
}

namespace {

// Where the next Lookback batch changes the prompt: the state up to there is the longest one that batch can reuse.
// Only where it saves at least a tail's worth of recompute and clear of the other checkpoints (0: none).
size_t hint_checkpoint(size_t hint, size_t best_len, size_t prompt_size, std::array<size_t, 2> others, size_t gap) {
    constexpr size_t margin = 16;  // tokens at the seam can be merged differently
    const auto apart = [&](size_t other) { return other == 0 || hint + gap <= other || other + gap <= hint; };
    const bool usable = hint > margin && hint + margin < prompt_size && hint >= best_len + gap;
    return usable && apart(others[0]) && apart(others[1]) ? hint - margin : 0;
}

}  // namespace

// Two kinds of intermediate checkpoint besides the one at the start of the last message.
// Fixed end behind growing content (the auto-mode reviewer: rules, action log, then the same question; new actions
// come before the question): if the prompt deviates from a stashed one only far behind what can be reused, the rest
// of the old one (tail) is probably the fixed end. A checkpoint `tail` tokens before the end fits next time. Before,
// the state (it cannot be rewound) was stashed only at the start of the last message and the whole log was
// recomputed every time (~11,500 tokens, 9 s).
// Fork: a long common start with another conversation and separate ways afterwards (Claude Code in another project:
// same system prompt up to the working directory; a reset conversation). A checkpoint there saves the next new
// conversation its start, also across a restart (SSD).
Generator::CheckpointPlan Generator::plan_checkpoints(const std::vector<int32_t>& prompt, size_t best_len,
                                                      size_t hint) const {
    size_t lcp = 0, tail = 0;
    auto consider = [&](const std::vector<int32_t>& t) {
        const size_t n = std::min(t.size(), prompt.size());
        const size_t l = std::mismatch(t.begin(), t.begin() + n, prompt.begin()).first - t.begin();
        if (l > lcp && l < t.size()) lcp = l, tail = t.size() - l;
    };
    for (const Stashed& e : stash_) consider(e.tokens());
    for (int s = 0; s < backend_.seqs(); s++)
        consider(backend_.snap_tokens_of(s));  // also conversations in other slots
    constexpr size_t margin = 16;              // tokens at the seam can be merged differently
    const CheckpointThresholds th = checkpoint_thresholds();
    CheckpointPlan plan;
    // Create or advance a checkpoint once lost-token recompute exceeds the break-even multiple of measured stash time.
    if (slots_ >= 2 && lcp >= best_len + th.tail_min && tail <= th.tail_max && prompt.size() > tail + margin)
        plan.tail = prompt.size() - tail - margin;
    if (slots_ >= 2 && lcp >= best_len + th.fork_min && lcp > margin) plan.fork = lcp - margin;
    if (plan.tail && plan.fork + th.tail_min > plan.tail) plan.tail = 0;  // same place: the one at the fork stays
    if (slots_ >= 2) plan.hint = hint_checkpoint(hint, best_len, prompt.size(), {plan.fork, plan.tail}, th.tail_min);
    return plan;
}

// A checkpoint from the SSD, if it matches longer than everything in RAM: taken in as a stashed conversation, or, for a
// file that does not fit into free RAM and a backend that accepts it, mapped and restored from the file (pick 3)
void Generator::load_disk_checkpoint(const std::vector<int32_t>& prompt, Source& src, PrefillInfo& info) {
    const std::optional<OnDisk> od = disk_writer_.find_best(prompt, src.len, want_images_);
    if (!od) return;
    const LoadMode mode = load_mode(ckpt_policy_, *od, src.len, backend_.stash_in_pieces());
    if (mode == LoadMode::Refuse) return;
    const auto ts = Clock::now();
    const backend::SnapLayout layout = backend_.snap_layout();
    const CheckpointExpect want{fingerprint_,           od->tokens, m_.dims().vocab,
                                backend_.state_bytes(), &layout,    &od->images};
    if (mode == LoadMode::Mapped) {
        std::string why;
        src.mapped = read_checkpoint_mapped(od->path, want, mapped_owned_budget(), why);
        if (!src.mapped || !backend_.snap_fits(src.mapped->snap)) {
            // never silent: a matching file that is not used says why, with the numbers
            fprintf(stderr, "Checkpoint of %zu tokens on the SSD not restored: %s (file %.0f MB)\n", od->tokens.size(),
                    src.mapped ? "the slot cannot take its state" : why.c_str(),
                    static_cast<double>(disk_file_bytes(od->path)) / 1e6);
            return src.mapped.reset();
        }
        src.pick = 3, src.len = od->tokens.size(), info.disk_ms = ms_since(ts);
        return;
    }
    const ScopedKeep keep_guard(keep_);
    if (src.pick == 2) keep_ = stash_[src.stash].used;
    make_room_for(od->tokens, static_cast<double>(backend_.stash_bytes()));
    backend::HostSnap raw;
    std::vector<float> logits;
    const auto tr = Clock::now();
    const bool read_ok = disk_read(*od, raw, logits);
    if (read_ok) ckpt_policy_.observe_disk(static_cast<double>(disk_file_bytes(od->path)), ms_since(tr) * 1e-3, true);
    if (read_ok) {
        Stashed got;
        got.snap = dedup_insert(std::move(raw), stash_peers(), backend_.snap_layout(), fingerprint_);
        got.logits = std::move(logits);
        got.ckpt = true, got.used = ++clock_;
        stash_.push_back(std::move(got));
        sync_stash_stats();
        src.pick = 2, src.stash = stash_.size() - 1, src.len = od->tokens.size();
        info.disk_ms = ms_since(ts);
        return;
    }
    // Broken or foreign: delete it, otherwise it is read again with every request
    fprintf(stderr, "Checkpoint unusable, deleted: %s\n", od->path.c_str());
    std::error_code ec;
    std::filesystem::remove(od->path, ec);
    disk_writer_.erase(od->path);
    keep_ = 0;
    // make_room_for may have evicted earlier entries and shifted stash_ indices
    src = find_source(prompt);
}

// Brings the megakernel to the chosen source; returns how many prompt tokens it already holds. A restore whose copy
// stalled (backend/stall.h) leaves the slot invalid: the prompt is computed from the start instead of failing.
size_t Generator::restore_source(const Source& src, PrefillInfo& info) {
    size_t from = 0;
    try {
        from = restore_chosen(src, info);
        chat.commit(backend_.slot(), src.pick <= 1);  // after the stash of the old conversation inside restore_chosen
    } catch (const backend::CopyStalled& e) {
        fprintf(stderr, "Restore failed: %s; the prompt is computed from the start\n", e.what());
        keep_ = 0;
        info.slot = -1;
        slot_rewinds(backend_.slot());
        backend_.reset();  // the stalled copy has ended (CopyStalled is thrown only then), so this cannot hang on it
        chat.commit(backend_.slot(), false);
    }
    // Whatever was restored is a verified prefix of the prompt: from here the slot holds the prompt's images
    slot_images() = want_images_;
    return from;
}

size_t Generator::restore_chosen(const Source& src, PrefillInfo& info) {
    if (src.pick == 0) return backend_.tokens().size();
    if (src.pick == 1) {
        slot_rewinds(backend_.slot());
        backend_.load_state();  // end of the previous prompt
        return backend_.tokens().size();
    }
    const auto ts = Clock::now();
    if (src.pick == 3) return restore_mapped(src, info);
    if (src.pick == 2) {
        // The chosen entry stays stashed (checkpoints are needed again); marked as used last, so trim_stash evicts it
        // last
        const ScopedKeep keep_guard(keep_);
        keep_ = stash_[src.stash].used = ++clock_;  // mark: stash_current moves and deletes entries
        stash_[src.stash].hits++;
        keep_current();
        info.keep_ms = ms_since(ts);  // the conversation that left the slot, not part of fetching this one
        const auto fetch = Clock::now();
        const auto it = std::find_if(stash_.begin(), stash_.end(), [&](const Stashed& s) { return s.used == keep_; });
        if (it == stash_.end()) {
            keep_ = 0;
            info.slot = -1;
            slot_rewinds(backend_.slot());
            backend_.reset();
            return 0;
        }
        slot_rewinds(backend_.slot());
        if (it->snap.shared()) {
            const backend::HostSnap full = materialize_snap(it->snap, backend_.snap_layout());
            backend_.unstash(full);
        } else {
            backend_.unstash(it->snap.local);
        }
        snap_logits() = it->logits;
        keep_ = 0;
        trim_stash();
        info.slot = 1;
        info.swap_ms = ms_since(fetch);
        info.replayed = backend_.unstash_replays();
        return backend_.tokens().size();
    }
    keep_current();
    trim_stash();
    info.swap_ms = ms_since(ts);
    info.slot = -1;
    slot_rewinds(backend_.slot());
    if (backend_.pos() > 0 || backend_.has_state()) backend_.reset();
    return 0;
}

// Start of the last message before the answer (MessageSeams: the openers of the format); 0: none
size_t Generator::last_message_start(const std::vector<int32_t>& prompt, size_t from) const {
    return slots_ < 2 ? 0 : seams_.last_message_start(prompt, from);
}

size_t Generator::save_seam(const std::vector<int32_t>& prompt) const {
    const size_t k = ephemeral_suffix_.size();
    if (k == 0 || prompt.size() <= k) return 0;
    return std::equal(ephemeral_suffix_.begin(), ephemeral_suffix_.end(), prompt.end() - (ptrdiff_t)k)
               ? prompt.size() - k
               : 0;
}

// Computes the prompt up to `at`, stashes a checkpoint there and returns the new `from`. All of it goes through the
// prefill, as in a cold run of the whole prompt, so a hit on the checkpoint computes the same bits as that run.
// The state has no logits: it continues longer prompts only
size_t Generator::checkpoint_at(const std::vector<int32_t>& prompt, size_t from, size_t at, CkKind kind,
                                PrefillInfo& info) {
    run_prompt(prompt.data() + from, at - from, false);
    slot_rewinds(backend_.slot(), true);
    backend_.save_state();
    snap_logits().clear();
    const auto ts = Clock::now();
    stash_current(true, kind == CkKind::tail, kind == CkKind::hint);
    if (kind == CkKind::fork) ckpt_to_disk(at);  // the ones that move with every request do not go to the SSD
    trim_stash();
    info.swap_ms += ms_since(ts);
    hand_over(ms_since(ts));  // the stash and the last layers ran without the others; the tail pass follows
    info.ckpt = at;
    return at;
}

// A head, not a live conversation or a moving tail or hint checkpoint: a prompt that continues it starts a conversation
// as far as the cache knows
bool Generator::after_head(const Source& src) const {
    return src.pick == 3 ||
           (src.pick == 2 && stash_[src.stash].ckpt && !stash_[src.stash].tail && !stash_[src.stash].hint);
}

// Ascending, otherwise a later checkpoint prevents the earlier ones (the state cannot be rewound)
size_t Generator::write_checkpoints(const std::vector<int32_t>& prompt, size_t from, const CheckpointPlan& plan,
                                    PrefillInfo& info, bool after_fork) {
    struct Ck {
        size_t at, min;
        CkKind kind;
    };
    const CheckpointThresholds th = checkpoint_thresholds();
    std::array<Ck, 4> cks{{{plan.fork, th.fork_min, CkKind::fork},
                           {last_message_start(prompt, from), head_floor(th, from, after_fork), CkKind::fork},
                           {plan.hint, th.tail_min, CkKind::hint},
                           {plan.tail, th.tail_min, CkKind::tail}}};
    std::sort(cks.begin(), cks.end(), [](const Ck& a, const Ck& b) { return a.at < b.at; });
    for (const Ck& c : cks)
        if (c.at && c.at >= from + c.min) {
            from = checkpoint_at(prompt, from, c.at, c.kind, info);
            if (c.kind == CkKind::tail) info.tail = true;
        }
    return from;
}

PrefillInfo Generator::prefill(const std::vector<int32_t>& prompt, size_t hint) {
    tona::nan::new_epoch();  // a request: every NaN site may report once more
    const auto t0 = Clock::now();
    if ((int64_t)prompt.size() >= max_ctx_)
        throw std::runtime_error(std::format("prompt of {} tokens, context {}", prompt.size(), max_ctx_));
    if (prompt.empty()) throw std::runtime_error("empty prompt");
    if (pending() && dfl_) backend_.draft(pending(), nullptr, 0), pending() = 0;
    auto secs = [&] { return std::chrono::duration<double>(Clock::now() - t0).count(); };
    Source src = find_source(prompt);
    const CheckpointPlan plan = plan_checkpoints(prompt, src.len, hint);
    PrefillInfo info;
    load_disk_checkpoint(prompt, src, info);
    // Behind a checkpoint the rest stays in the prefill however short it is: a cold run of the whole prompt prefilled
    // it
    const bool after_ckpt = src.pick == 3 || (src.pick == 2 && stash_[src.stash].ckpt);
    const bool after_fork = after_head(src);
    size_t from = restore_source(src, info);
    info.reused = from;
    if (from == prompt.size()) {  // same prompt again: nothing to compute
        last_logits_ = snap_logits();
        info.seconds = secs();
        return info;
    }
    const size_t computed = prompt.size() - from;
    const size_t written = write_checkpoints(prompt, from, plan, info, after_fork);
    const size_t seam = save_seam(prompt);
    if (seam > 0) {
        if (written < seam) {
            run_prompt(prompt.data() + written, seam - written, false, true);
            slot_rewinds(backend_.slot(), true);
            backend_.save_state();
            snap_logits().clear();
        }
        const size_t tail_from = std::max(written, seam);
        run_prompt(prompt.data() + tail_from, prompt.size() - tail_from, true, true);
    } else {
        run_prompt(prompt.data() + written, prompt.size() - written, true, after_ckpt || written > from);
        slot_rewinds(backend_.slot(), true);
        backend_.save_state();
        snap_logits() = last_logits_;
    }
    info.computed = computed;
    info.seconds = secs();
    return info;
}

}  // namespace tona::server
