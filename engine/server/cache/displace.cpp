// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The running conversation leaves its slot (issue #1644): to the RAM stash, else to the SSD before its rows are
// overwritten. With other streams running the write goes in pieces between their passes while only the request that
// needs the slot waits (wait_for_displacement); alone, keep_current() writes it to the end.
#include <chrono>
#include <cstdio>
#include <optional>

#include "server/cache/displace_mark.h"
#include "server/cache/image_tags.h"
#include "server/cache/keep_check.h"
#include "server/generator.h"

namespace tona::server {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

void log_late(size_t tokens) {
    fprintf(stderr, "Conversation of %zu tokens not saved: its file did not end in time\n", tokens);
}

}  // namespace

// The tokens of the restore point that no file holds
size_t Generator::displace_open() {
    const std::vector<int32_t>& t = backend_.snap_tokens();
    const std::optional<OnDisk> held = disk_writer_.find_best(t, 0, image_tags_upto(slot_images(), t.size()));
    return t.size() - (held ? held->tokens.size() : 0);
}

// What a displacement would write: nothing when a file holds the conversation or is being written for it, when there
// is no SSD, when nostore/given_up/RAM blocks it, or when writing costs more than recomputing the open tokens.
std::optional<size_t> Generator::displace_plan(bool log) {
    if (disk_dir_.empty()) return std::nullopt;
    const int slot = backend_.slot();
    if (chat.write_mark(slot).nostore) {
        if (log)
            fprintf(stderr, "Conversation of %zu tokens not saved: tona_store is false\n",
                    backend_.snap_tokens().size());
        return std::nullopt;
    }
    const std::vector<int32_t>& t = backend_.snap_tokens();
    if (t.size() < checkpoint_thresholds().stash_min) return std::nullopt;
    if (displace_.is(slot, tokens_key(t)) && displace_.given_up) return std::nullopt;
    if (disk_writer_.has_or_pending(t, image_tags_upto(slot_images(), t.size()))) return std::nullopt;
    const size_t open = displace_open();
    const double bytes = static_cast<double>(backend_.stash_bytes()) + snap_logits().size() * sizeof(float);
    if (!KeepRule::disk_ram_fits(*this, bytes)) return std::nullopt;
    if (ckpt_policy_.write_pays(bytes, open, disk_writer_.write_bytes_s())) return open;
    if (log)
        fprintf(stderr,
                "Conversation of %zu tokens not saved: writing it costs more than computing the %zu tokens no "
                "file holds\n",
                t.size(), open);
    return std::nullopt;
}

// Another conversation's file that a request waits for goes to its end first, within its own bound: a caller that
// cannot wait (a stream that resumes, a restore from a file) must not lose either chat.
void Generator::finish_other_file() {
    while (pieces_ && displace_.running && !halting_.load(std::memory_order_acquire) && Clock::now() < displace_.until)
        pieces_pump(true);
    if (pieces_ && displace_.running) pieces_.reset(), displace_.given_up = true;
    if (!pieces_) displace_.running = false;
}

// What keep_current() writes, and until when. None: the conversation is held, not worth it, or its file was given up.
std::optional<Generator::KeepPlan> Generator::keep_plan() {
    const std::vector<int32_t>& t = backend_.snap_tokens();
    const bool same = displace_.is(backend_.slot(), tokens_key(t));
    const bool given_up = same && displace_.given_up;
    const bool adopt = pieces_ && pieces_->slot() == backend_.slot() && pieces_->tokens() == t;
    if (!adopt) finish_other_file();
    // A file in progress for this state is finished here (its name is reserved, so the plan would call it held)
    const bool waited = adopt && same && displace_.running;  // wait_for_displacement started it: its deadline holds
    const Clock::time_point marked = displace_.until;
    const std::optional<size_t> open = adopt ? std::optional<size_t>(displace_open()) : displace_plan(true);
    if (same) displace_ = {};
    if (given_up) return log_late(t.size()), std::nullopt;
    if (!open) return std::nullopt;
    return KeepPlan{adopt, waited ? marked : deadline_after(recompute_s(*open))};
}

// The running conversation leaves its slot (another one is restored or begins there). The RAM stash takes it if it
// can; otherwise it goes to the SSD before its rows are overwritten, unless a file there already holds it nearly to
// its end: only the tokens no file holds decide, and the write must take less time than computing them again. The
// request that takes the slot waits at most that long; a file in pieces that does not end by then is dropped (its
// temp file goes with it). A file that wait_for_displacement started goes on from where it is, and one it gave up on
// is not started again. Every outcome is one log line.
void Generator::keep_current() {
    if (stash_current() || disk_dir_.empty()) return;
    if (backend_.unstash_replays()) {  // a file would not save time: the restore computes the conversation again
        fprintf(stderr, "Conversation of %zu tokens not saved: this backend replays a restored conversation\n",
                backend_.snap_tokens().size());
        return;
    }
    const std::optional<KeepPlan> plan = keep_plan();
    if (!plan) return;
    const auto t0 = Clock::now();
    std::function<bool()> engine_wait = std::move(others_wait_);  // the waiting request is the one that takes the slot
    // A stop ends the write, and the half file goes, as in the stop pieces
    others_wait_ = [this, until = plan->until] {
        return halting_.load(std::memory_order_acquire) || Clock::now() >= until;
    };
    const size_t n = backend_.snap_tokens().size();
    bool ok = plan->adopt || disk_only_write();
    while (ok && pieces_ && !others_wait_()) pieces_pump(true);
    if (pieces_) pieces_.reset(), ok = false;
    others_wait_ = std::move(engine_wait);
    if (ok)
        fprintf(stderr, "Conversation of %zu tokens not stashed, saved to the SSD instead in %.0f ms\n", n,
                ms_since(t0));
    else
        fprintf(stderr, "Conversation of %zu tokens not saved: the SSD write did not start or end in time\n", n);
}

// The slot `prompt` would take, when its conversation leaves the slot and the RAM stash refuses it; -1 otherwise
int Generator::displace_slot(const std::vector<int32_t>& prompt, const std::vector<int>& busy) {
    if (disk_dir_.empty() || !reads_in_pieces(backend_) || halting_.load(std::memory_order_acquire)) return -1;
    const int s = choose_slot(prompt, busy);
    if (s < 0 || !backend_.slot_active(s)) return -1;
    backend_.use_slot(s);
    if (!backend_.has_state()) return -1;
    const Source src = find_source(prompt);
    if (src.pick == 0 || src.pick == 1) return -1;      // the slot continues: nothing leaves it
    if (src.pick == 2) keep_ = stash_[src.stash].used;  // stash_current must not delete the entry it will fetch
    return stash_current() ? -1 : s;
}

void Generator::restore_slot(int slot) noexcept {
    try {
        if (backend_.slot() != slot) backend_.use_slot(slot);
    } catch (const std::exception& e) {
        fprintf(stderr, "Slot %d not selected again: %s\n", slot, e.what());
    }
}

// The request `prompt` is about to take a slot while other streams (`busy`) run. If the conversation in the slot it
// would take is displaced and the RAM stash refuses it, its file in pieces is opened here and takes one piece per
// round of the engine (pieces_pump) while the streams go on: Wait. Go once the file is complete, was given up, or there
// is nothing to write; keep_current() then returns at once. Asked again every round, so a changed situation (a slot
// that became free, a chat that was forgotten) gets a new decision. The engine takes the same path as before for
// requests with images (their rows are set only after the slot is chosen) and when the disk checkpoint load of
// begin_prefill finds a longer source than find_source does; load_disk_checkpoint is never called here.
Generator::Displace Generator::wait_for_displacement(const std::vector<int32_t>& prompt, const std::vector<int>& busy) {
    struct Leave {
        Generator& g;
        int slot;
        uint64_t& keep;
        ~Leave() {
            keep = 0;
            g.restore_slot(slot);
        }
    } leave{*this, backend_.slot(), keep_};
    const int s = displace_slot(prompt, busy);
    return s < 0 ? Displace::Go : displace_file(s);
}

// One file at a time: while another conversation's file is open, a request that would displace a second one waits for
// it (within the bound of that file). True: wait.
bool Generator::displace_behind_other() {
    if (!pieces_ || !displace_.running) return false;
    if (!halting_.load(std::memory_order_acquire) && Clock::now() < displace_.until) return true;
    log_late(pieces_->tokens().size());
    pieces_.reset();
    displace_.running = false;
    displace_.given_up = true;
    return false;
}

// Opens the file of the conversation in the current slot without pumping it. false: no file in pieces (a whole copy
// went to the writer thread, or nothing could be written): the request goes on.
bool Generator::displace_start() {
    const auto t0 = Clock::now();
    if (!disk_only_write(-1, true)) return false;
    if (pieces_) return true;
    fprintf(stderr, "Conversation of %zu tokens not stashed, saved to the SSD instead in %.0f ms\n",
            backend_.snap_tokens().size(), ms_since(t0));
    return false;
}

// The file of the conversation in slot `s` (current): start it, or look after the one that runs
Generator::Displace Generator::displace_file(int s) {
    const std::vector<int32_t>& t = backend_.snap_tokens();
    const uint64_t key = tokens_key(t);
    if (displace_.is(s, key) && displace_.given_up) return Displace::Go;
    const bool mine = pieces_ && pieces_->slot() == s && pieces_->tokens() == t;
    const std::optional<size_t> open = mine ? std::optional<size_t>(displace_open()) : displace_plan(false);
    if (!open) return Displace::Go;
    if (!mine && displace_behind_other()) return Displace::Wait;
    if (!mine && !displace_start()) return Displace::Go;
    if (!displace_.is(s, key) || !displace_.running)
        displace_ = {true, false, s, key, deadline_after(recompute_s(*open))};
    if (!halting_.load(std::memory_order_acquire) && Clock::now() < displace_.until) return Displace::Wait;
    log_late(t.size());
    pieces_.reset();
    displace_.running = false, displace_.given_up = true;
    return Displace::Go;
}

}  // namespace tona::server
