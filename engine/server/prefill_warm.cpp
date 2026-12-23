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

struct PiecesJob {
    const backend::Backend& be;
    DiskCacheWriter& writer;
    uint64_t fingerprint;
    const std::vector<backend::ImageTag>& images;
    const std::vector<float>& logits;
    PieceLimits limits;
    double budget_s;  // the file is worth writing only if it takes less than computing its tokens again
    std::function<bool()> cancel;
};

// The restore point to the SSD through one small buffer: the recurrent part and the head in RAM, the KV rows read plane
// by plane, a piece at a time (cache/piece_size.h), so the size of the conversation does not matter. On this thread,
// before the slot takes its next pass (the restore point must not change while it is read).
bool write_in_pieces(const PiecesJob& j) {
    backend::HostSnap head;
    try {
        j.be.stash_head(head);
    } catch (const backend::CopyStalled&) {
        return false;
    }
    head.image_tags = j.images;
    KvPieces kv;
    kv.adaptive = j.limits, kv.budget_s = j.budget_s;
    for (const size_t w : j.be.stash_plane_bytes()) kv.planes.push_back({w, static_cast<size_t>(head.pos)});
    kv.rows = [&](size_t plane, size_t row0, size_t rows, uint8_t* scratch) {
        return j.be.stash_kv_rows(plane, row0, rows, scratch);
    };
    const bool ok = j.writer.write_now(head.tokens, j.images, !j.logits.empty(), [&](const std::string& tmp) {
        return write_checkpoint_pieces(tmp, j.fingerprint, j.logits, head, kv, j.cancel);
    });
    // The first one only: a long session writes many, and the line tells a test which path produced the file
    static std::atomic_flag logged;
    if (ok && !logged.test_and_set())
        fprintf(stderr, "Checkpoint of %zu tokens written to the SSD in pieces (pause %.1f ms per piece)\n",
                head.tokens.size(), j.limits.pause_s * 1e3);
    return ok;
}

}  // namespace

// The follow-up request continues the messages of the warm-up, not its end: the template closes the last message and
// opens the answer (when it has an opener), which the follow-up does not have. The head ends before them
// (MessageSeams), minus the seam margin of the fork checkpoint. 0: no such place.
size_t Generator::warm_cut(const std::vector<int32_t>& prompt) const { return seams_.warm_cut(prompt, 16); }

// The file through one small buffer. Nobody else waits for it: it does not start while a stream decodes or a real
// request is queued, it stops between two pieces when one arrives (no file, the next checkpoint tries again), and when
// the running mean rate says it takes longer than computing the tokens again.
bool Generator::disk_write_in_pieces(double free, const std::vector<backend::ImageTag>& images) {
    const size_t n = backend_.snap_tokens().size();
    const double head = head_bytes(backend_);
    const PieceLimits limits =
        piece_limits(backend_, free, head, pass_cost_.predict(1, 1, static_cast<int64_t>(n)) / 1e3);
    const double need = head + static_cast<double>(limits.min_bytes);
    if (!backend::transient_fits(need, free)) {
        log_skip_once(transient_skip_logged_, n, need, free);
        return false;
    }
    const auto others = [this] { return others_wait_ && others_wait_(); };
    if (others()) return false;
    return write_in_pieces({backend_, disk_writer_, fingerprint_, images, snap_logits(), limits,
                            static_cast<double>(n) / ckpt_policy_.prefill_tok_s(),
                            [this, others] { return (abort_ && abort_()) || others(); }});
}

// The saved state to the SSD without a stash entry. A snapshot that fits the stash rule is copied as before; one that
// does not (the stash reserve asks for more free RAM than a machine has next to its model) is a transient copy: it
// needs the peak of the copy plus the transient floor (priority.h), is the only one in existence (the writer thread
// holds it until the file is complete), is never in stash_ and pushes no entry out. No RAM left for it: no file, one
// log line.
bool Generator::disk_only_write() {
    const std::vector<int32_t>& tokens = backend_.snap_tokens();
    if (disk_dir_.empty() || tokens.size() < checkpoint_thresholds().stash_min) return false;
    const std::vector<backend::ImageTag> images = image_tags_upto(slot_images(), tokens.size());
    if (disk_writer_.has_or_pending(tokens, images)) return false;
    const double bytes = static_cast<double>(backend_.stash_bytes()) + snap_logits().size() * sizeof(float);
    const double free = backend::free_ram_bytes();
    const bool whole = backend::stash_fits(bytes, ram_gb_, free, 0);
    // A backend that reads its restore point in pieces needs the head and one piece, not the conversation
    if (!whole && reads_in_pieces(backend_)) return disk_write_in_pieces(free, images);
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

}  // namespace tona::server
