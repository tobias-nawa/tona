// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/scheduler/prefill_interleave.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <format>
#include <stdexcept>

#include "base/nan_guard.h"
#include "base/progress.h"
#include "core/image_rows.h"
#include "server/engine.h"
#include "server/http_util.h"

namespace tona::server {

namespace {

using Clock = std::chrono::steady_clock;

double secs_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

double now_ms_with(const std::function<double()>& slice_clock) {
    if (slice_clock) return slice_clock();
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

void push_segment(std::vector<PrefillSegment>& segs, const std::vector<int32_t>& prompt, PrefillSegment seg,
                  size_t pf_min, bool prefill_on) {
    const size_t len = seg.to - seg.from;
    const bool has_img = std::any_of(prompt.begin() + static_cast<ptrdiff_t>(seg.from),
                                     prompt.begin() + static_cast<ptrdiff_t>(seg.to), backend::is_virtual_token);
    const RunSplit sp = split_run(len, seg.final_seg, seg.force_prefill || has_img, pf_min, prefill_on);
    seg.prefill_total = sp.prefill;
    seg.forward_total = sp.forward;
    segs.push_back(seg);
}

bool eligible_interleave(const Job& j) { return !j.warm && j.spans.empty() && !j.cancel; }

size_t pick_prefill_idx(const std::vector<std::shared_ptr<Job>>& jobs, size_t rr) {
    int best_prio = 3;
    for (const auto& j : jobs) best_prio = std::min(best_prio, j->prio());
    const size_t n = jobs.size();
    for (size_t off = 0; off < n; ++off) {
        const size_t idx = (rr + off) % n;
        if (jobs[idx]->prio() == best_prio) return idx;
    }
    return 0;
}

void recover_prefill_session(Generator& gen, PrefillSession& s) {
    try {
        gen.abort_prefill(s, true);
    } catch (const std::exception& re) {
        fprintf(stderr, "%s Prefill recovery failed: %s\n", hms().c_str(), re.what());
    }
}

void recover_admit_failure(Generator& gen, const std::vector<int>& busy) {
    const int cur_slot = gen.backend().slot();
    if (std::find(busy.begin(), busy.end(), cur_slot) != busy.end()) return;
    try {
        gen.recover();
    } catch (const std::exception& re) {
        fprintf(stderr, "%s Backend recovery failed: %s\n", hms().c_str(), re.what());
    }
}

}  // namespace

PrefillSession Generator::begin_prefill(const std::vector<int32_t>& prompt, const std::vector<int>& busy, size_t hint) {
    tona::nan::new_epoch();
    PrefillSession s;
    s.t0 = Clock::now();
    if (static_cast<int64_t>(prompt.size()) >= max_ctx_)
        throw std::runtime_error(std::format("prompt of {} tokens, context {}", prompt.size(), max_ctx_));
    if (prompt.empty()) throw std::runtime_error("empty prompt");

    select_slot(prompt, busy);
    s.slot = backend_.slot();
    if (pending() && dfl_) backend_.draft(pending(), nullptr, 0), pending() = 0;
    s.prompt = prompt;

    Source src = find_source(prompt);
    const CheckpointPlan plan = plan_checkpoints(prompt, src.len, hint);
    load_disk_checkpoint(prompt, src, s.info);
    const bool after_ckpt = src.pick == 3 || (src.pick == 2 && stash_[src.stash].ckpt);
    const bool after_fork = after_head(src);
    const size_t from = restore_source(src, s.info, prompt.size());
    s.info.reused = from;
    if (from == prompt.size()) {
        s.last_logits = snap_logits();
        s.info.seconds = secs_since(s.t0);
        s.finished = true;
        return s;
    }
    s.tokens_computed_total = prompt.size() - from;

    const CheckpointThresholds th = checkpoint_thresholds();
    struct Ck {
        size_t at, min;
        CkKind kind;
    };
    std::array<Ck, 4> cks{{{plan.fork, th.fork_min, CkKind::fork},
                           {last_message_start(prompt, from), head_floor(th, from, after_fork), CkKind::fork},
                           {plan.hint, th.tail_min, CkKind::hint},
                           {plan.tail, th.tail_min, CkKind::tail}}};
    std::sort(cks.begin(), cks.end(), [](const Ck& a, const Ck& b) { return a.at < b.at; });

    const bool pf_on = backend_.prefill_chunk() > 0;
    const size_t pf_min = static_cast<size_t>(std::max(0, pf_min_));
    size_t cur = from;
    for (const Ck& c : cks) {
        if (c.at && c.at >= cur + c.min) {
            PrefillSegment seg;
            seg.from = cur, seg.to = c.at, seg.save_ckpt = true, seg.ckpt_tail = c.kind == CkKind::tail,
            seg.ckpt_hint = c.kind == CkKind::hint;
            push_segment(s.segs, prompt, seg, pf_min, pf_on);
            cur = c.at;
        }
    }
    const size_t written = cur;
    const size_t seam = save_seam(prompt);
    if (seam > 0) {
        if (written < seam) {
            PrefillSegment seg;
            seg.from = written, seg.to = seam, seg.force_prefill = true, seg.save_seam = true;
            push_segment(s.segs, prompt, seg, pf_min, pf_on);
        }
        PrefillSegment tail;
        tail.from = std::max(written, seam), tail.to = prompt.size(), tail.final_seg = true, tail.force_prefill = true;
        push_segment(s.segs, prompt, tail, pf_min, pf_on);
    } else {
        PrefillSegment fin;
        fin.from = written, fin.to = prompt.size(), fin.final_seg = true;
        fin.force_prefill = after_ckpt || written > from;
        fin.save_final = true;
        push_segment(s.segs, prompt, fin, pf_min, pf_on);
    }
    s.plan = SlicePlan(slice_budget_ms_, static_cast<size_t>(std::max(1, backend_.prefill_chunk())),
                       static_cast<size_t>(std::max(0, pf_slice_)));
    return s;
}

void Generator::finish_prefill_segment(PrefillSession& s) {
    const PrefillSegment& seg = s.segs[s.seg_idx];
    const size_t V = m_.dims().vocab;
    const int32_t* fwd = s.prompt.data() + seg.from + seg.prefill_total;
    for (size_t i = 0; i < seg.forward_total;) {
        const int nb = static_cast<int>(std::min<size_t>(4, seg.forward_total - i));
        const float* lg = backend_.forward(fwd + i, nb);
        std::copy(lg + static_cast<size_t>(nb - 1) * V, lg + static_cast<size_t>(nb) * V, last_logits_.begin());
        backend_.commit(nb);
        if (dfl_)
            backend_.draft(nb, nullptr, 0);
        else if (backend_.has_mtp())
            backend_.mtp_fill(-1);
        i += static_cast<size_t>(nb);
    }
    if (seg.save_ckpt) {
        slot_rewinds(backend_.slot(), true);
        backend_.save_state();
        snap_logits().clear();
        const auto ts = Clock::now();
        stash_current(true, seg.ckpt_tail, seg.ckpt_hint);
        if (!seg.ckpt_tail && !seg.ckpt_hint) ckpt_to_disk(seg.to);
        trim_stash();
        s.info.swap_ms += ms_since(ts);
        s.info.ckpt = seg.to;
        if (seg.ckpt_tail) s.info.tail = true;
    } else if (seg.save_seam) {
        slot_rewinds(backend_.slot(), true);
        backend_.save_state();
        snap_logits().clear();
    } else if (seg.save_final) {
        slot_rewinds(backend_.slot(), true);
        backend_.save_state();
        snap_logits() = last_logits_;
    }
    ++s.seg_idx;
    if (s.seg_idx >= s.segs.size()) {
        s.last_logits = last_logits_;
        s.info.computed = s.tokens_computed_total;
        s.info.seconds = secs_since(s.t0);
        s.finished = true;
    }
}

double Generator::step_prefill(PrefillSession& s, double budget_ms) {
    if (s.done()) return 0.0;
    backend_.use_slot(s.slot);
    s.plan.set_budget_ms(budget_ms);

    PrefillSegment& seg = s.segs[s.seg_idx];
    double took = 0.0;
    if (seg.prefill_done < seg.prefill_total) {
        const size_t rem = seg.prefill_total - seg.prefill_done;
        const size_t k = s.plan.next(rem);
        const double t0 = now_ms_with(slice_clock_);
        backend_.prefill(s.prompt.data() + seg.from + seg.prefill_done, static_cast<int>(k));
        took = now_ms_with(slice_clock_) - t0;
        s.plan.done(k, took);
        ckpt_policy_.observe_prefill(k, took * 1e-3);
        seg.prefill_done += k;
        s.tokens_since_start += k;
        if (seg.prefill_done < seg.prefill_total) return took;
    }
    finish_prefill_segment(s);
    return took;
}

void Generator::finish_prefill_to_logits(const PrefillSession& s) {
    if (s.slot >= 0) backend_.use_slot(s.slot);
    last_logits_ = s.last_logits;
}

void Generator::abort_prefill(PrefillSession& s, bool recover) {
    const int slot = s.slot;
    s.slot = -1;
    s.finished = true;
    if (slot >= 0) snap_logits_[slot].clear();
    if (recover) {
        if (slot >= 0) {
            pending_[static_cast<size_t>(slot)] = 0;
            try {
                backend_.use_slot(slot);
            } catch (const std::exception&) {
                slot_rewinds(-1);
                backend_.recover();
                throw;
            }
        } else {
            pending() = 0;
        }
        slot_rewinds(-1);
        backend_.recover();
        return;
    }
    if (slot >= 0) {
        backend_.use_slot(slot);
        slot_rewinds(slot);
        backend_.reset();
        pending() = 0;
    }
}

bool Generator::stash_prefill_progress(PrefillSession& s) {
    if (s.done() || s.slot < 0 || slots_ < 2) return false;
    const PrefillSegment& seg = s.segs[s.seg_idx];
    if (seg.prefill_done == 0 || seg.prefill_done >= seg.prefill_total) return false;
    backend_.use_slot(s.slot);
    if (backend_.tokens().size() < checkpoint_thresholds().stash_min) return false;
    slot_rewinds(s.slot, true);
    backend_.save_state();
    snap_logits().clear();
    if (backend_.stash_bytes() == 0) return false;
    stash_current(true, false);
    trim_stash();
    const bool kept = std::any_of(stash_.begin(), stash_.end(),
                                  [&](const Stashed& e) { return e.tokens() == backend_.snap_tokens(); });
    if (!kept) return false;
    slot_rewinds(s.slot);
    backend_.reset();
    pending() = 0;
    snap_logits_[s.slot].clear();
    s.slot = -1;
    s.finished = true;
    return true;
}

bool Engine::should_interleave_queue() const {
    if (!interleave_ || gen_.seqs() <= 1 || gen_.backend().prefill_chunk() <= 0) return false;
    if (!prefills_.empty()) return true;
    if (static_cast<int>(act_.size()) >= gen_.seqs()) return false;
    const size_t floor_toks = gen_.slice_floor();
    std::lock_guard lk(mu_);
    size_t real_waiting = 0;
    bool has_multi_chunk = false;
    for (const auto& j : q_) {
        if (!eligible_interleave(*j)) continue;
        ++real_waiting;
        if (j->prompt.size() > floor_toks) has_multi_chunk = true;
        if (real_waiting >= 2 && has_multi_chunk) return true;
    }
    return false;
}

void Engine::prune_cancelled_prefills() {
    for (auto it = prefills_.begin(); it != prefills_.end();) {
        if (!it->job->cancel) {
            ++it;
            continue;
        }
        const int slot = it->session.slot;
        if (slot >= 0) gen_.backend().use_slot(slot);
        log_stopped(*it->job, slot >= 0 ? (size_t)std::max<int64_t>(0, gen_.backend().pos()) : 0);
        gen_.abort_prefill(it->session);
        if (slot >= 0) std::erase(prefilling_slots_, slot);
        it->job->error = "cancelled";
        close(*it->job);
        it = prefills_.erase(it);
    }
}

bool Engine::head_needs_plain_admit() const {
    if (static_cast<int>(act_.size() + prefills_.size()) >= gen_.seqs()) return false;
    std::lock_guard lk(mu_);
    const auto it =
        std::min_element(q_.begin(), q_.end(), [](const auto& a, const auto& b) { return a->prio() < b->prio(); });
    return it != q_.end() && !(*it)->warm && !(*it)->idle && !eligible_interleave(**it);
}

void Engine::admit_interleaved_prefills() {
    prune_cancelled_parked();
    prune_cancelled_prefills();
    while (static_cast<int>(act_.size() + prefills_.size()) < gen_.seqs()) {
        std::shared_ptr<Job> jp;
        {
            std::lock_guard lk(mu_);
            if (quit_) return;
            auto it = std::find_if(q_.begin(), q_.end(), [](const auto& j) { return j->cancel.load(); });
            if (it == q_.end()) {
                // Best priority first, as admit() would pick. A best job that cannot interleave (images, warm-up)
                // stops interleaved admission: it must not wait behind lower-priority text jobs (admit_pending).
                it = next_job(q_, !act_.empty() || !parked_.empty() || !prefills_.empty());
                if (it != q_.end() && !eligible_interleave(**it)) it = q_.end();
            }
            if (it == q_.end()) break;
            jp = *it;
        }
        // Not taken out of q_ before the check: a job that waits for a displaced conversation keeps its place
        if (!claim_queued(jp)) return;
        if (jp->cancel) {
            jp->error = "cancelled";
            close(*jp);
            continue;
        }
        const std::vector<int> busy = busy_slots();
        try {
            gen_.chat.next = jp->mark;
            PrefillSession sess = gen_.begin_prefill(jp->prompt, busy, jp->ckpt_at);
            jp->live_t0 = tona::progress::now();
            tona::progress::prefill(0, 0);
            jp->live_state = 1;
            if (sess.done()) {
                jp->info = sess.info;
                gen_.finish_prefill_to_logits(sess);
                start_generation(std::move(jp));
                continue;
            }
            prefilling_slots_.push_back(sess.slot);
            prefills_.push_back({std::move(jp), std::move(sess)});
        } catch (const std::exception& e) {
            admit_failed(*jp, e, busy);
        }
    }
}

// begin_prefill threw: a slot without memory means the request waits, else it ends with the error
void Engine::admit_failed(Job& j, const std::exception& e, const std::vector<int>& busy) {
    if (dynamic_cast<const SlotUnavailable*>(&e)) return requeue_job(j);
    fprintf(stderr, "%s Request failed: %s\n", hms().c_str(), e.what());
    if (!j.prompt.empty() && static_cast<int64_t>(j.prompt.size()) < gen_.max_ctx()) recover_admit_failure(gen_, busy);
    j.error = e.what(), close(j);
}

bool Engine::maybe_rotate_prefill(size_t idx) {
    if (static_cast<int>(act_.size() + prefills_.size()) < gen_.seqs()) return false;
    bool has_waiter = false;
    {
        std::lock_guard lk(mu_);
        has_waiter = std::any_of(q_.begin(), q_.end(), [](const auto& j) { return eligible_interleave(*j); });
    }
    if (!has_waiter) return false;
    ActivePrefill& p = prefills_[idx];
    const size_t min_rotate = std::max(gen_.slice_floor(), gen_.checkpoint_thresholds().tail_min);
    if (p.session.tokens_since_start < min_rotate) return false;
    const int slot = p.session.slot;
    if (!gen_.stash_prefill_progress(p.session)) return false;
    std::erase(prefilling_slots_, slot);
    std::shared_ptr<Job> jp = std::move(p.job);
    prefills_.erase(prefills_.begin() + static_cast<ptrdiff_t>(idx));
    jp->live_state = 0;
    {
        std::lock_guard lk(mu_);
        std::erase(cur_, jp);
        q_.push_back(std::move(jp));
    }
    return true;
}

void Engine::run_interleaved_decode(double took_ms, double budget_ms) {
    if (act_.empty()) return;
    const double win_ms = interleave_decode_window_ms(took_ms, budget_ms, act_.size(), prefills_.size());
    const auto t0 = Clock::now();
    step(live_streams());
    while (!act_.empty() && ms_since(t0) < win_ms) step(live_streams());
}

void Engine::step_interleaved_prefill() {
    prune_cancelled_prefills();
    if (prefills_.empty()) {
        if (!act_.empty()) step(live_streams());
        return;
    }
    std::vector<std::shared_ptr<Job>> jobs;
    jobs.reserve(prefills_.size());
    for (const auto& p : prefills_) jobs.push_back(p.job);
    const size_t idx = pick_prefill_idx(jobs, prefill_rr_);
    prefill_rr_ = (idx + 1) % prefills_.size();

    const double budget_ms = interleave_slice_budget_ms(yield_ms_, explicit_yield_ms_, act_.size(), prefills_.size());
    double took = 0.0;
    try {
        const Job& j = *prefills_[idx].job;
        const backend::ScopedPrefillAbort stop(gen_.backend(), [&j] { return j.cancel.load(); });
        took = gen_.step_prefill(prefills_[idx].session, budget_ms);
    } catch (const backend::PrefillAborted&) {
        prune_cancelled_prefills();  // the job is cancelled: its slot is reset, the job closed as cancelled
        run_interleaved_decode(0.0, budget_ms);
        return;
    } catch (const std::exception& e) {
        fprintf(stderr, "%s Prefill slice failed: %s\n", hms().c_str(), e.what());
        ActivePrefill failed = std::move(prefills_[idx]);
        prefills_.erase(prefills_.begin() + static_cast<ptrdiff_t>(idx));
        const int slot = failed.session.slot;
        recover_prefill_session(gen_, failed.session);
        if (slot >= 0) std::erase(prefilling_slots_, slot);
        if (failed.job->attempt++ == 0 && !failed.job->cancel) {
            failed.job->live_state = 0;
            std::lock_guard lk(mu_);
            std::erase(cur_, failed.job);
            q_.push_front(std::move(failed.job));
        } else {
            failed.job->error = e.what();
            close(*failed.job);
        }
        run_interleaved_decode(took, budget_ms);
        return;
    }

    if (prefills_[idx].session.done()) {
        ActivePrefill done = std::move(prefills_[idx]);
        prefills_.erase(prefills_.begin() + static_cast<ptrdiff_t>(idx));
        std::erase(prefilling_slots_, done.session.slot);
        done.job->info = done.session.info;
        gen_.finish_prefill_to_logits(done.session);
        start_generation(std::move(done.job));
    } else if (prefills_[idx].job->cancel) {
        prune_cancelled_prefills();
    } else {
        maybe_rotate_prefill(idx);
    }
    run_interleaved_decode(took, budget_ms);
}

void Engine::cleanup_prefills() {
    for (auto& p : prefills_) {
        const int slot = p.session.slot;
        gen_.abort_prefill(p.session);
        if (slot >= 0) std::erase(prefilling_slots_, slot);
        p.job->error = "shutdown";
        close(*p.job);
    }
    prefills_.clear();
}

void Engine::prune_cancelled_parked() {
    if (parked_.empty()) return;
    std::vector<std::shared_ptr<Job>> gone;
    std::erase_if(parked_, [&](ParkedAct& p) {
        if (!p.act->job->cancel) return false;
        gone.push_back(p.act->job);
        return true;
    });
    if (gone.empty()) return;
    {
        std::lock_guard lk(mu_);
        parked_n_ = static_cast<int>(parked_.size());
    }
    for (const auto& jp : gone) close(*jp);
}

void Engine::cleanup_parked() {
    for (auto& p : parked_) {
        p.act->job->error = "shutdown";
        close(*p.act->job);
    }
    parked_.clear();
    std::lock_guard lk(mu_);
    parked_n_ = 0;
}

}  // namespace tona::server
