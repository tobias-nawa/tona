// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Warm-up prefill (max_tokens 0): compute a prompt like a request would, store the checkpoints, generate nothing
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <format>
#include <functional>
#include <limits>
#include <stdexcept>

#include "base/stall.h"
#include "core/memory/budget.h"
#include "core/memory/priority.h"
#include "server/cache/image_tags.h"
#include "server/checkpoint_file.h"
#include "server/generator.h"

namespace tona::server {

namespace {

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// Limits of the pieces of one file. Pause: one token interval of a decode pass at this depth (what a parallel stream
// can wait without a visible stutter; the cost model is measured, or the backend's prior before that). Smallest piece:
// one row of every plane. Largest: the free RAM above the transient floor that the head leaves.
PieceLimits piece_limits(const backend::Backend& be, double free, double head, double pause_s) {
    PieceLimits l;
    l.pause_s = std::max(pause_s, std::numeric_limits<double>::min());  // 0 would mean fixed pieces
    for (const size_t w : be.stash_plane_bytes()) l.min_bytes += w;
    const double room = free - backend::transient_floor_gb() * 1e9 - head;
    l.max_bytes = static_cast<size_t>(std::max(room, static_cast<double>(l.min_bytes)));
    return l;
}

bool reads_in_pieces(const backend::Backend& be) { return be.stash_in_pieces() && !be.stash_plane_bytes().empty(); }

// What stays in RAM next to one piece: everything of the restore point except its KV rows (state, pool, dring)
double head_bytes(const backend::Backend& be) {
    size_t row = 0;
    for (const size_t w : be.stash_plane_bytes()) row += w;
    const size_t kv = row * be.snap_tokens().size(), all = be.stash_bytes();
    return static_cast<double>(all > kv ? all - kv : 0);
}

void log_skip_once(bool& logged, size_t tokens, double need, double free) {
    if (!logged)
        fprintf(stderr,
                "Checkpoint of %zu tokens not written to the SSD: needs %.1f GB, floor %.1f GB, free RAM %.1f GB; "
                "further skips are not logged\n",
                tokens, need / 1e9, backend::transient_floor_gb(), free / 1e9);
    logged = true;
}

// The rows of the job are those of its restore point while the slot still holds its tokens and its snapshot is that
// conversation or a longer one (every place that rewinds ends the job through slot_rewinds; this is the check behind
// them). A longer snapshot keeps the rows below the job's position, and a Mega reads them by the first
// min(position, VRAM cells) rows, which only grows.
std::string pieces_not_current(const backend::Backend& be, const PiecesJob& job) {
    const std::vector<int32_t>& live = be.tokens();
    const std::vector<int32_t>& snap = be.snap_tokens();
    const auto extends = [&](const std::vector<int32_t>& t) {
        return t.size() >= job.tokens().size() && std::equal(job.tokens().begin(), job.tokens().end(), t.begin());
    };
    if (!be.slot_active(job.slot())) return "its slot is no longer active";
    if (!extends(snap)) return std::format("the restore point holds {} tokens that are not the job's", snap.size());
    if (!extends(live)) return std::format("the slot holds {} tokens that are not the job's", live.size());
    const double free = backend::free_ram_bytes(), floor = backend::transient_floor_gb() * 1e9;
    if (free < floor) return std::format("free RAM {:.2f} GB is below the floor {:.2f} GB", free / 1e9, floor / 1e9);
    return {};
}

// The end of a job: the rate of its pieces goes to the policy, a written file is logged once, a dropped job says why.
// The first line only: a long session writes many, and the line tells a test which path produced the file
void finish_pieces(std::unique_ptr<PiecesJob>& job, PiecesJob::Step st, CheckpointPolicy& policy) {
    static std::atomic_flag logged;
    if (st != PiecesJob::Step::Done) return end_pieces_job(job, {});
    policy.observe_disk(static_cast<double>(job->kv_written()), job->kv_busy_s(), false);
    if (!logged.test_and_set())
        fprintf(stderr, "Checkpoint of %zu tokens written to the SSD in pieces\n", job->tokens().size());
    job.reset();
}

// Waits for the files that were queued: true if they are written. At the deadline or on a second stop signal the
// queue is dropped and the write in flight is cancelled, so no .tmp stays behind.
bool wait_for_writer(DiskCacheWriter& w, std::chrono::steady_clock::time_point deadline,
                     const std::function<bool()>& abort) {
    using namespace std::chrono;
    while (!w.wait_idle_until(std::min(deadline, steady_clock::now() + milliseconds(50)))) {
        if (steady_clock::now() >= deadline || (abort && abort())) {
            w.abort_writes();
            w.wait_idle_until(steady_clock::now() + seconds(5));
            return false;
        }
    }
    return true;
}

}  // namespace

// The follow-up request continues the messages of the warm-up, not its end: the template closes the last message and
// opens the answer (when it has an opener), which the follow-up does not have. The head ends before them
// (MessageSeams), minus the seam margin of the fork checkpoint. 0: no such place.
size_t Generator::warm_cut(const std::vector<int32_t>& prompt) const { return seams_.warm_cut(prompt, 16); }

// The file through one small buffer, over many calls: the head is copied now, the KV rows follow one piece per pass
// (pieces_pump). Nobody else waits for it: it does not start while a stream decodes or a real request is queued, it
// goes one piece at a time while they run, and it ends when the running mean rate or the clock says it takes longer
// than computing the tokens again.
bool Generator::disk_write_in_pieces(double free, const std::vector<backend::ImageTag>& images, double pause_s) {
    const size_t n = backend_.snap_tokens().size();
    const double head = head_bytes(backend_);
    const PieceLimits limits = piece_limits(
        backend_, free, head, pause_s > 0 ? pause_s : pass_cost_.predict(1, 1, static_cast<int64_t>(n)) / 1e3);
    const double need = head + static_cast<double>(limits.min_bytes);
    if (!backend::transient_fits(need, free)) {
        log_skip_once(transient_skip_logged_, n, need, free);
        return false;
    }
    if (others_wait_ && others_wait_()) return false;
    pieces_.reset();  // one at a time
    PiecesJob::Spec spec{disk_writer_, fingerprint_, snap_logits(), {}, {}, backend_.slot()};
    try {
        backend_.stash_head(spec.head);
    } catch (const backend::CopyStalled&) {
        return false;
    }
    spec.head.image_tags = images;
    for (const size_t w : backend_.stash_plane_bytes())
        spec.kv.planes.push_back({w, static_cast<size_t>(spec.head.pos)});
    spec.kv.adaptive = limits, spec.kv.budget_s = recompute_s(n);
    spec.kv.rows = [this](size_t plane, size_t row0, size_t rows, uint8_t* scratch) {
        return backend_.stash_kv_rows(plane, row0, rows, scratch);
    };
    pieces_ = PiecesJob::open(std::move(spec));
    if (!pieces_) return false;
    pieces_pump(true);
    return true;
}

// One piece on the engine thread between two passes: no kernel of the megakernel waits for the CPU there, and the rows
// below the restore point were written by passes that have completed (a pass ends with its tokens read back). Several
// pieces in a row if `idle`, until a request arrives. A job whose slot is not the running one waits (idle: the slot
// is selected, nothing else runs).
void Generator::pieces_pump(bool idle) {
    try {
        while (pieces_) {
            if (backend_.slot() != pieces_->slot()) {
                if (!idle) return;
                if (!backend_.slot_active(pieces_->slot())) return end_pieces_job(pieces_, "its slot is gone");
                backend_.use_slot(pieces_->slot());
            }
            if (const std::string why = pieces_not_current(backend_, *pieces_); !why.empty())
                return end_pieces_job(pieces_, why);
            const PiecesJob::Step st = pieces_->step();
            if (st != PiecesJob::Step::More) return finish_pieces(pieces_, st, ckpt_policy_);
            if (!idle || (others_wait_ && others_wait_())) return;
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "Checkpoint in pieces dropped: %s\n", e.what());
        pieces_.reset();
    }
}

// The conversation of a mapped file into the slot: the running one is stashed first, the rows are copied from the
// mapping by the backend (a piece at a time, read ahead since the mapping, cache given back after), and the mapping
// ends here so that nothing keeps the file open (Windows cannot replace or delete it meanwhile). A copy that fails
// leaves the slot empty, never half filled.
size_t Generator::restore_mapped(const Source& src, PrefillInfo& info) {
    MappedLoad& m = *src.mapped;
    const auto ts = std::chrono::steady_clock::now();
    keep_current();
    trim_stash();
    const double bytes = static_cast<double>(m.snap.kv_size());
    try {
        slot_rewinds(backend_.slot());
        backend_.unstash(m.snap);
    } catch (...) {
        m = MappedLoad{};
        slot_rewinds(backend_.slot());
        backend_.reset();
        throw;
    }
    if (m.drop_cache) m.drop_cache();
    static std::atomic_flag logged;  // the first one only: the line tells a proof which path restored the slot
    if (!logged.test_and_set())
        fprintf(stderr, "Checkpoint of %zu tokens restored from its mapping on the SSD\n", m.snap.tokens.size());
    snap_logits() = std::move(m.logits);
    m = MappedLoad{};
    ckpt_policy_.observe_disk(bytes, ms_since(ts) * 1e-3, true);
    info.slot = 1, info.swap_ms = ms_since(ts);
    return backend_.tokens().size();
}

// The saved state to the SSD without a stash entry. A snapshot that fits the stash rule is copied as before; one that
// does not (the stash reserve asks for more free RAM than a machine has next to its model) is a transient copy: it
// needs the peak of the copy plus the transient floor (priority.h), is the only one in existence (the writer thread
// holds it until the file is complete), is never in stash_ and pushes no entry out. No RAM left for it: no file, one
// log line.
bool Generator::disk_only_write(double pause_s) {
    const std::vector<int32_t>& tokens = backend_.snap_tokens();
    if (disk_dir_.empty() || tokens.size() < checkpoint_thresholds().stash_min) return false;
    const std::vector<backend::ImageTag> images = image_tags_upto(slot_images(), tokens.size());
    if (disk_writer_.has_or_pending(tokens, images)) return false;
    const double bytes = static_cast<double>(backend_.stash_bytes()) + snap_logits().size() * sizeof(float);
    const double free = backend::free_ram_bytes();
    const bool whole = backend::stash_fits(bytes, ram_gb_, free, 0);
    // A backend that reads its restore point in pieces needs the head and one piece, not the conversation
    if (!whole && reads_in_pieces(backend_)) return disk_write_in_pieces(free, images, pause_s);
    if (!whole && !backend::transient_fits(bytes, free)) {
        log_skip_once(transient_skip_logged_, tokens.size(), bytes, free);
        return false;
    }
    if (!whole && !disk_writer_.transient_free()) return false;  // another copy is being written: not a RAM reason
    backend::HostSnap snap;
    try {
        backend_.stash(snap);
    } catch (const backend::CopyStalled&) {
        return false;
    }
    snap.image_tags = images;
    if (whole) {
        disk_write(std::move(snap), snap_logits());
        return true;
    }
    return disk_writer_.enqueue_transient(std::move(snap), snap_logits());
}

// Seconds to compute `tokens` again. Before a prefill was measured (a start that read its conversation from the SSD)
// the prior of the thresholds can lie far above a large model's rate, which would end a file before its time: no
// limit then, as with the missing disk rate (the write is the measurement).
double Generator::recompute_s(size_t tokens) const {
    if (!ckpt_policy_.has_prefill()) return std::numeric_limits<double>::infinity();
    return static_cast<double>(tokens) / ckpt_policy_.prefill_tok_s();
}

// The running conversation leaves its slot (another one is restored or begins there). The RAM stash takes it if it
// can; otherwise it goes to the SSD before its rows are overwritten, unless a file there already holds it nearly to
// its end: only the tokens no file holds decide, and the write must take less time than computing them again. The
// request that takes the slot waits at most that long; a file in pieces that does not end by then is dropped (its
// temp file goes with it). Every outcome is one log line.
void Generator::keep_current() {
    if (stash_current() || disk_dir_.empty()) return;
    const std::vector<int32_t>& t = backend_.snap_tokens();
    const std::vector<backend::ImageTag> images = image_tags_upto(slot_images(), t.size());
    if (disk_writer_.has_or_pending(t, images)) return;
    const std::optional<OnDisk> held = disk_writer_.find_best(t, 0, images);
    const size_t open = t.size() - (held ? held->tokens.size() : 0);
    const double bytes = static_cast<double>(backend_.stash_bytes()) + snap_logits().size() * sizeof(float);
    if (!ckpt_policy_.write_pays(bytes, open, disk_writer_.write_bytes_s())) {
        fprintf(stderr,
                "Conversation of %zu tokens not saved: writing it costs more than computing the %zu tokens no "
                "file holds\n",
                t.size(), open);
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto until = t0 + std::chrono::duration<double>(recompute_s(open));
    std::function<bool()> engine_wait = std::move(others_wait_);  // the waiting request is the one that takes the slot
    // A stop ends the write, and the half file goes, as in the stop pieces
    others_wait_ = [this, until] {
        return halting_.load(std::memory_order_acquire) || std::chrono::steady_clock::now() >= until;
    };
    const size_t n = t.size();
    bool ok = disk_only_write();
    while (ok && pieces_ && std::chrono::steady_clock::now() < until) pieces_pump(true);
    if (pieces_) pieces_.reset(), ok = false;
    others_wait_ = std::move(engine_wait);
    if (ok)
        fprintf(stderr, "Conversation of %zu tokens not stashed, saved to the SSD instead in %.0f ms\n", n,
                ms_since(t0));
    else
        fprintf(stderr, "Conversation of %zu tokens not saved: the SSD write did not start or end in time\n", n);
}

// The checkpoint at `at` tokens of a fork: the stash entry when the stash took it, otherwise a transient snapshot
void Generator::ckpt_to_disk(size_t at) {
    bool found = false;
    for (const Stashed& e : stash_)
        if (e.ckpt && e.tokens().size() == at) disk_write(e), found = true;
    if (!found && backend_.snap_tokens().size() == at) (void)disk_only_write();
}

// Stores the state at the end of the computed part. On the SSD only: a RAM copy of every warm-up would push the
// conversations in use out of the stash. Without an SSD directory the stash is the only place for it.
void Generator::store_warm(PrefillInfo& info, bool logits) {
    pieces_pump(true);  // the file of the stage before ends first (or stays open only when a request waits)
    slot_rewinds(backend_.slot(), true);
    backend_.save_state();
    snap_logits() = logits ? last_logits_ : std::vector<float>{};
    const auto ts = std::chrono::steady_clock::now();
    if (disk_dir_.empty()) {
        stash_current(true);
        trim_stash();
    } else if (backend_.snap_tokens().size() >= checkpoint_thresholds().stash_min) {
        if (!disk_only_write()) return;
    } else {
        return;
    }
    info.swap_ms += ms_since(ts);
    info.ckpt = backend_.snap_tokens().size();
}

// Stages: the head (warm_cut) and the end of the prompt. A real request that arrives meanwhile stops the
// computation at the next slice boundary (abort_); what was computed so far is kept if it is at least one slice,
// so a later warm-up of the same prompt continues there.
PrefillInfo Generator::prefill_warm(const std::vector<int32_t>& prompt, std::function<bool()> stop) {
    const auto t0 = std::chrono::steady_clock::now();
    if ((int64_t)prompt.size() >= max_ctx_)
        throw std::runtime_error(std::format("prompt of {} tokens, context {}", prompt.size(), max_ctx_));
    if (prompt.empty()) throw std::runtime_error("empty prompt");
    if (pending() && dfl_) backend_.draft(pending(), nullptr, 0), pending() = 0;
    struct Reset {
        Generator& g;
        ~Reset() { g.abort_ = nullptr, g.aborted_ = false; }
    } reset{*this};
    abort_ = std::move(stop), aborted_ = false;
    Source src = find_source(prompt);
    PrefillInfo info;
    load_disk_checkpoint(prompt, src, info);
    const size_t from = restore_source(src, info);
    info.reused = from;
    size_t pos = from;
    const size_t cut = warm_cut(prompt);
    bool logits = true;  // the state has the logits of its last token
    for (const size_t at : {cut > from ? cut : 0, prompt.size()}) {
        if (!at) continue;
        if (at > pos) {
            // The head is a checkpoint inside the prompt (prefill only, see checkpoint_at); the end is a whole prompt.
            // After a checkpoint even a short rest stays in the prefill, as in a cold run
            const RunResult r = run_prompt(prompt.data() + pos, at - pos, at == prompt.size(), pos > 0);
            pos += r.done, logits = r.logits;
        } else {
            last_logits_ = snap_logits();  // the whole prompt was already there
            logits = !last_logits_.empty();
        }
        if (aborted_ && pos - from < slice_floor()) break;  // less than one slice: not worth a checkpoint
        store_warm(info, logits);
        if (aborted_) break;
    }
    info.done = pos, info.computed = pos - from, info.aborted = aborted_;
    info.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return info;
}

struct StopSaver {
    using Clock = std::chrono::steady_clock;
    Generator& g;
    const StopSaveLimits& lim;
    Clock::time_point t0 = Clock::now(), deadline;
    std::vector<StopCandidate> cand;
    StopRates rates;

    StopSaver(Generator& gen, const StopSaveLimits& l)
        : g(gen),
          lim(l),
          deadline(t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(l.budget_s))) {}
    double left_s() const { return std::chrono::duration<double>(deadline - Clock::now()).count(); }
    bool aborted() const { return lim.abort && lim.abort(); }

    // The slot's restore point (the end of its last prompt, with its logits), then the stash entries newest first
    void collect() {
        const size_t min_tokens = g.checkpoint_thresholds().stash_min;
        const std::vector<int32_t>& point = g.backend_.snap_tokens();
        if (lim.state_valid && g.backend_.slot_active(g.backend_.slot()) && point.size() >= min_tokens &&
            !g.disk_writer_.has_or_pending(point, image_tags_upto(g.slot_images(), point.size())))
            cand.push_back({point.size(),
                            static_cast<double>(g.backend_.stash_bytes() + g.snap_logits().size() * sizeof(float)),
                            g.ckpt_policy_.stash_s(), -1});
        std::vector<size_t> by_use;
        for (size_t i = 0; i < g.stash_.size(); i++) {
            const Generator::Stashed& e = g.stash_[i];
            if (!e.ckpt && e.tokens().size() >= min_tokens && !g.disk_writer_.has_or_pending(e.tokens(), e.images()))
                by_use.push_back(i);
        }
        std::sort(by_use.begin(), by_use.end(),
                  [&](size_t a, size_t b) { return g.stash_[a].used > g.stash_[b].used; });
        for (const size_t i : by_use) {
            const Generator::Stashed& e = g.stash_[i];
            cand.push_back({e.tokens().size(),
                            static_cast<double>(e.snap.logical_bytes() + e.logits.size() * sizeof(float)), 0.0,
                            static_cast<int>(i)});
        }
        rates = {g.disk_writer_.write_bytes_s(), g.ckpt_policy_.prefill_tok_s()};
    }

    // Never silent: a conversation that is not saved says why, with the numbers
    void say_skipped(const std::vector<size_t>& chosen) const {
        for (size_t i = 0; i < cand.size(); i++) {
            if (std::find(chosen.begin(), chosen.end(), i) != chosen.end()) continue;
            fprintf(stderr,
                    "Conversation of %zu tokens not saved at the stop: writing it takes %.1f s, computing it again "
                    "%.1f s, budget %.1f s\n",
                    cand[i].tokens, stop_write_s(cand[i], rates),
                    static_cast<double>(cand[i].tokens) / std::max(rates.prefill_tok_s, 1e-9), lim.budget_s);
        }
    }

    // One file; false: out of time or aborted, the unfinished file is removed
    bool write_one(const StopCandidate& c) {
        if (c.source >= 0) {
            g.disk_write(g.stash_[static_cast<size_t>(c.source)]);
            return wait_for_writer(g.disk_writer_, deadline, lim.abort);
        }
        if (g.disk_only_write(left_s() / kStopPiecesPerBudget)) {
            while (g.pieces_ && left_s() > 0) g.pieces_pump(true);
            if (g.pieces_) return g.pieces_.reset(), false;
        }
        return wait_for_writer(g.disk_writer_, deadline, lim.abort);
    }

    bool on_disk(const StopCandidate& c) const {
        const bool slot = c.source < 0;
        const std::vector<int32_t>& toks =
            slot ? g.backend_.snap_tokens() : g.stash_[static_cast<size_t>(c.source)].tokens();
        return g.disk_writer_.has_or_pending(toks, slot ? image_tags_upto(g.slot_images(), toks.size())
                                                        : g.stash_[static_cast<size_t>(c.source)].images());
    }

    StopSaved run() {
        StopSaved out;
        collect();
        const std::vector<size_t> chosen = choose_stop_saves(cand, rates, lim.budget_s);
        out.skipped = static_cast<int>(cand.size() - chosen.size());
        say_skipped(chosen);
        double total = 0;
        for (const size_t k : chosen) total += cand[k].bytes;
        if (chosen.empty()) return out;
        fprintf(stderr, "Saving %zu conversation%s (%.1f GB)...\n", chosen.size(), chosen.size() == 1 ? "" : "s",
                total / 1e9);
        g.set_others_wait([this] { return left_s() <= 0 || aborted(); });  // ends a file in pieces
        for (const size_t k : chosen) {
            const StopCandidate& c = cand[k];
            // the measured rate replaces the first guess as files are written: a file that would not end is not begun
            if (stop_write_s(c, {g.disk_writer_.write_bytes_s(), rates.prefill_tok_s}) > left_s() || aborted()) break;
            const bool in_time = write_one(c);
            if (on_disk(c)) out.files++, out.bytes += c.bytes;
            if (!in_time) break;
        }
        g.set_others_wait(nullptr);
        out.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
        return out;
    }
};

// A server that stops saves its conversations to the SSD (TONA_PROMPT_CACHE): the state in VRAM and the entries of the
// RAM stash that are not on disk yet, newest first, each only if its file is cheaper than computing it again and if it
// ends within the time that is left (cache/stop_save.h). Called with the engine thread ended. A file that runs out of
// time is cancelled and removed, not left half written.
StopSaved Generator::persist_on_stop(const StopSaveLimits& lim) {
    if (disk_dir_.empty()) return {};
    if (lim.budget_s <= 0) return fprintf(stderr, "No conversation saved at the stop: no time is left\n"), StopSaved{};
    if (!lim.state_valid)
        fprintf(stderr, "The state of the running conversation is not saved at the stop (a request was running)\n");
    return StopSaver(*this, lim).run();
}

// RAM and slots of a deleted chat; the files are the writer's (DiskCacheWriter::forget). A stash entry or an idle slot
// that more than one chat holds keeps the others and only loses this tag; one that no chat holds goes.
ForgetCounts Generator::forget(uint64_t tag, bool all, const std::vector<int>& busy) {
    ForgetCounts n;
    std::erase_if(stash_, [&](Stashed& e) {
        const bool gone = ChatSlots::release(e.mark.tags, tag, all) || all;
        n.stash += gone;
        return gone;
    });
    for (int s = 0; s < backend_.seqs(); s++) {
        if (std::find(busy.begin(), busy.end(), s) != busy.end() || !backend_.slot_active(s)) continue;
        if (!ChatSlots::release(chat.slot[s].mark.tags, tag, all) && !all) continue;
        backend_.use_slot(s);
        slot_rewinds(s);
        if (!backend_.deactivate_slot(s)) backend_.reset();
        pending_[static_cast<size_t>(s)] = 0;
        snap_logits_[s].clear();
        chat.slot[s] = {};
        n.slots++;
    }
    sync_stash_stats();
    const ForgetStats st = disk_writer_.forget(tag, all);
    n.files = st.files, n.failed = st.failed, n.bytes = st.bytes;
    return n;
}

}  // namespace tona::server
