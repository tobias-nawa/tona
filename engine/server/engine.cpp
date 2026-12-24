// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/engine.h"

#include <algorithm>
#include <cstdlib>

#include "base/env.h"
#include "base/progress.h"
#include "core/memory/priority.h"
#include "server/cache/image_tags.h"
#include "server/http_util.h"
#include "server/request_options.h"
#include "server/scheduler/stop_match.h"

namespace tona::server {

namespace {

// Length of the start of s that consists of complete UTF-8 characters
size_t utf8_complete(const std::string& s) {
    size_t i = s.size();
    for (int k = 0; k < 4 && i > 0; k++) {
        const unsigned char c = s[i - 1];
        if ((c & 0xc0) == 0x80) {  // continuation byte
            i--;
            continue;
        }
        const int need = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 1;
        return (int)(s.size() - (i - 1)) >= need ? s.size() : i - 1;
    }
    return s.size();
}

}  // namespace

Engine::Engine(Generator& gen, const tona::Tokenizer& tok)
    : gen_(gen),
      tok_(tok),
      quantum_ms_(backend::effective_preempt_quantum_ms(backend::priority())),
      yield_ms_(tona::env::number("TONA_PREFILL_YIELD_MS", kPrefillYieldMs)),
      auto_preempt_(tona::env::integer("TONA_AUTO_PREEMPT", 1) != 0),
      slice_admit_(tona::env::integer("TONA_PREFILL_SLICE_ADMIT", 1) != 0),
      interleave_(tona::env::integer("TONA_PREFILL_INTERLEAVE", 1) != 0),
      explicit_yield_ms_(tona::env::text("TONA_PREFILL_YIELD_MS") != nullptr),
      hold_(HoldController::from_env(gen.backend())) {
    init_idle_recal();
    gen_.set_others_wait([this] { return others_wait(); });
    th_ = std::thread([this] { loop(); });
}

Engine::~Engine() { halt(), gen_.set_others_wait(nullptr); }

bool Engine::halt() {
    if (recal_) recal_->notify_request_arrival();
    {
        std::lock_guard lk(mu_);
        quit_ = true;
    }
    gen_.halt();  // a conversation being written to the SSD before its slot is reused ends now
    cv_.notify_all();
    if (th_.joinable()) th_.join();
    return stopped_idle_;
}

void Engine::submit(std::shared_ptr<Job> j) {
    if (recal_) recal_->notify_request_arrival();
    if (hold_) hold_->arrival(j->warm);  // before the job is queued: the hold has stopped when the engine takes it
    {
        std::lock_guard lk(mu_);
        q_.push_back(std::move(j));
        chat_flag_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
}

std::vector<Stream*> Engine::live_streams() const {
    std::vector<Stream*> live;
    live.reserve(act_.size());
    for (const auto& a : act_) live.push_back(a->st.get());
    return live;
}

std::vector<int> Engine::busy_slots() const {
    std::vector<int> busy;
    busy.reserve(act_.size() + prefilling_slots_.size());
    for (const auto& a : act_) busy.push_back(a->st->slot);
    busy.insert(busy.end(), prefilling_slots_.begin(), prefilling_slots_.end());
    return busy;
}

int Engine::pick_preempt_victim(const Job& incoming) const {
    if (!auto_preempt_ || incoming.warm || act_.empty()) return -1;
    int best = -1;
    for (size_t i = 0; i < act_.size(); i++) {
        const bool worse =
            best < 0 || act_[i]->job->prio() > act_[best]->job->prio() ||
            (act_[i]->job->prio() == act_[best]->job->prio() && act_[i]->resumed_at < act_[best]->resumed_at);
        if (worse) best = (int)i;
    }
    const Act& v = *act_[best];
    if (incoming.prio() < v.job->prio()) return best;
    if (incoming.prio() > v.job->prio() || quantum_ms_ < 0) return -1;
    if (v.st->passes <= v.resume_passes) return -1;
    const auto held_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - v.resumed_at).count();
    return held_ms >= quantum_ms_ ? best : -1;
}

bool Engine::park_act(size_t idx) {
    Act& a = *act_[idx];
    ParkedAct p;
    if (!gen_.park_stream(*a.st, p.snap)) return false;
    const auto now = std::chrono::steady_clock::now();
    a.gen_elapsed_s += std::chrono::duration<double>(now - a.t0).count();
    a.job->live_state = 3;
    a.job->cv.notify_all();
    p.act = std::move(act_[idx]);
    p.parked_at = now;
    act_.erase(act_.begin() + (ptrdiff_t)idx);
    parked_.push_back(std::move(p));
    {
        std::lock_guard lk(mu_);
        parked_n_ = (int)parked_.size();
    }
    return true;
}

int Engine::best_parked_idx() const {
    int best = -1;
    for (size_t i = 0; i < parked_.size(); i++) {
        const bool better = best < 0 || parked_[i].act->job->prio() < parked_[best].act->job->prio() ||
                            (parked_[i].act->job->prio() == parked_[best].act->job->prio() &&
                             parked_[i].parked_at < parked_[best].parked_at);
        if (better) best = (int)i;
    }
    return best;
}

bool Engine::resume_parked(size_t idx) {
    ParkedAct p = std::move(parked_[idx]);
    parked_.erase(parked_.begin() + (ptrdiff_t)idx);
    {
        std::lock_guard lk(mu_);
        parked_n_ = (int)parked_.size();
    }
    const std::vector<int> busy = busy_slots();
    try {
        if (!gen_.resume_stream(*p.act->st, p.snap, busy)) {
            p.act->job->error = "unable to resume parked stream";
            close(*p.act->job);
            return true;
        }
    } catch (const std::exception& e) {
        p.act->job->error = e.what();
        close(*p.act->job);
        return true;
    }
    const auto now = std::chrono::steady_clock::now();
    p.act->t0 = now;
    p.act->resumed_at = now;
    p.act->resume_passes = p.act->st->passes;
    p.act->job->live_t0 = tona::progress::now();
    p.act->job->live_state = 2;
    act_.push_back(std::move(p.act));
    return true;
}

bool Engine::admit_with_free_slot() {
    const int pidx = best_parked_idx();
    std::shared_ptr<Job> j;
    {
        std::lock_guard lk(mu_);
        const auto it = next_job(q_, !act_.empty() || !parked_.empty());
        if (it != q_.end() && !(pidx >= 0 && parked_[pidx].act->job->prio() <= (*it)->prio())) j = *it;
    }
    if (j) {
        if (!claim_queued(j)) return false;  // waits at its place in q_ (or was taken by somebody else)
        admit(std::move(j));
        return true;
    }
    return pidx >= 0 ? resume_parked((size_t)pidx) : false;
}

bool Engine::preempt_for_waiting() {
    if (!auto_preempt_ || act_.empty()) return false;
    std::shared_ptr<Job> q_peek;
    {
        std::lock_guard lk(mu_);
        auto it = next_job(q_, true);
        if (it != q_.end()) q_peek = *it;
    }
    const int pidx = best_parked_idx();
    const bool pick_q = q_peek && (pidx < 0 || q_peek->prio() <= parked_[pidx].act->job->prio());
    if (!pick_q && pidx < 0) return false;
    const Job& target = pick_q ? *q_peek : *parked_[pidx].act->job;
    const int victim = pick_preempt_victim(target);
    if (victim < 0 || !park_act((size_t)victim)) return false;
    if (!pick_q) return resume_parked((size_t)pidx);
    std::shared_ptr<Job> j;
    {
        std::lock_guard lk(mu_);
        auto it = next_job(q_, !act_.empty());
        if (it != q_.end()) {
            j = *it;
            q_.erase(it);
            cur_.push_back(j);
        }
    }
    if (j) admit(std::move(j));
    return true;
}

bool Engine::admit_or_resume() {
    prune_cancelled_parked();
    if ((int)(act_.size() + prefills_.size()) < gen_.seqs()) return admit_with_free_slot();
    return preempt_for_waiting();
}

bool Engine::quitting() const {
    std::lock_guard lk(mu_);
    return quit_;
}

void Engine::admit_pending() {
    while (should_interleave_queue()) {
        admit_interleaved_prefills();
        if (quitting() || !head_needs_plain_admit() || !admit_or_resume()) return;
    }
    while (admit_or_resume()) {
        if (quitting() || should_interleave_queue()) break;
    }
}

void Engine::loop() {
    while (true) {
        pump_pieces();
        if (act_.empty() && parked_.empty() && prefills_.empty()) {
            try {
                if (!wait_for_work()) break;
            } catch (const std::exception& e) {
                fprintf(stderr, "%s Idle wait failed: %s\n", hms().c_str(), e.what());
                if (quitting()) break;
                continue;
            }
        }
        try {
            mark_recal_busy();
            poll_pressure(false);
            gen_.park_idle_if_requested(busy_slots()), serve_forgets(), serve_card_calls();
        } catch (const std::exception& e) {
            fprintf(stderr, "%s Idle housekeeping failed: %s\n", hms().c_str(), e.what());
        }
        admit_pending();
        if (quitting()) break;
        if (!prefills_.empty()) {
            step_interleaved_prefill();
            continue;
        }
        if (act_.empty()) continue;
        step(live_streams());
    }
    stopped_idle_ = act_.empty() && prefills_.empty();
    cleanup_prefills();
    cleanup_parked();
}

// After an exception in a pass: reset all involved slots; requests without output start over, the others get the error
void Engine::fail_all(const std::exception& e) {
    fprintf(stderr, "%s Pass failed: %s\n", hms().c_str(), e.what());
    for (auto& a : act_) {
        gen_.use_slot(a->st->slot);
        gen_.recover();
        Job& j = *a->job;
        if (j.out_tokens == 0 && !j.cancel && j.attempt++ == 0) {
            j.live_state = 0;
            std::lock_guard lk(mu_);
            std::erase(cur_, a->job);
            q_.push_front(a->job);
        } else {
            j.error = e.what();
            close(j);
        }
        a->st->done = true, a->job.reset();
    }
    act_.clear();
}

// One pass over the running conversations, finish the ones that are done
void Engine::step(const std::vector<Stream*>& live) {
    try {
        gen_.advance(live);
    } catch (const std::exception& e) {
        fail_all(e);
        return;
    }
    for (auto& a : act_)
        if (a->st->done) finish(*a);
    std::erase_if(act_, [](const auto& a) { return !a->job; });
}

void Engine::close(Job& j) {
    j.live_state = 0;
    {
        std::lock_guard lk(mu_);
        std::erase_if(cur_, [&](const auto& p) { return p.get() == &j; });
        if (hold_ && cur_.empty() && q_.empty()) hold_->idle();
    }
    {
        std::lock_guard lk(j.mu);
        j.started = j.done = true;
    }
    j.cv.notify_all();
}

std::shared_ptr<Job> Engine::pop_slice_admit(const Job& prefilling, int best_act_prio) {
    const std::vector<int> busy = busy_slots();
    const size_t limit = gen_.slice_floor();
    std::lock_guard lk(mu_);
    if (quit_ || q_.empty()) return nullptr;
    auto it = next_slice_job(q_, prefilling.prio(), best_act_prio, [&](const Job& c) {
        return gen_.estimated_new_tokens(c.prompt, busy, image_tags_of(c.spans)) <= limit;
    });
    if (it == q_.end()) return nullptr;
    std::shared_ptr<Job> j = *it;
    q_.erase(it), cur_.push_back(j);
    return j;
}

void Engine::admit_at_slice_boundary(const Job& prefilling) {
    if (prefilling_slots_.size() != 1 || !prefilling.spans.empty()) return;
    while ((int)act_.size() + (int)prefilling_slots_.size() < gen_.seqs()) {
        int best = 3;
        for (const auto& a : act_) best = std::min(best, a->job->prio());
        std::shared_ptr<Job> j = pop_slice_admit(prefilling, best);
        if (!j) break;
        admit(std::move(j));
    }
}

void Engine::yield_slice(const Job& j, double window_ms) {
    if (slice_admit_) admit_at_slice_boundary(j);
    if (act_.empty()) return;
    const double until_ms = window_ms > 0 ? window_ms : yield_ms_;
    const auto t0 = std::chrono::steady_clock::now();
    while (!act_.empty() &&
           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() < until_ms)
        step(live_streams());
}

// A long prompt next to running conversations (or when another real request already waits on a multi-slot server):
// in slices of about TONA_PREFILL_YIELD_MS (default 1000, kPrefillYieldMs), with decode and slice-boundary admission
// in between. A truly solo prompt runs in one go so single-client layered prefill keeps full speed.
void Engine::install_yield(const Job& j, int best_prio) {
    if (!prefilling_slots_.empty() || yield_ms_ <= 0) return;
    const bool has_active = !act_.empty() && j.prio() >= best_prio;
    bool has_waiting = false;
    if (act_.empty() && slice_admit_ && !j.warm && gen_.seqs() > 1 && j.spans.empty() && j.prio() > 0) {
        std::lock_guard lk(mu_);
        has_waiting = std::any_of(q_.begin(), q_.end(), [](const auto& q) { return !q->warm; });
    }
    if (!has_active && !has_waiting) return;
    gen_.set_yield([this, &j](double window_ms) { yield_slice(j, window_ms); });
}

// A warm-up gives way when its client is gone or a real request waits (checked at every prefill slice)
bool Engine::interrupted(const Job& j) {
    if (j.cancel) return true;
    std::lock_guard lk(mu_);
    return std::any_of(q_.begin(), q_.end(), [](const auto& q) { return !q->warm; });
}

// The prompt through the generator; the rows of its images are at the backend for the time of the prefill
PrefillInfo Engine::prefill_with_images(Job& j) {
    auto run = [&] {
        return j.warm ? gen_.prefill_warm(j.prompt, [this, &j] { return interrupted(j); })
                      : gen_.prefill(j.prompt, j.ckpt_at);
    };
    if (j.spans.empty()) return run();
    if (!image_rows_) throw std::runtime_error("this server has no image encoder");
    const backend::ImageRows* rows = image_rows_->begin(j.spans, j.images, j.prompt.size());
    if (!gen_.backend().set_image_rows(rows)) throw std::runtime_error("this backend cannot take image rows");
    gen_.set_prompt_images(image_tags_of(j.spans));
    struct Clear {
        Engine& e;
        ~Clear() {
            e.gen_.set_prompt_images({});
            e.gen_.backend().set_image_rows(nullptr);
            e.image_rows_->end();
        }
    } clear{*this};
    return run();
}

// Pick a slot and compute the prompt; on an error once more from scratch, then report it. false: the job is closed.
bool Engine::prefill_job(Job& j, const std::vector<int>& busy) {
    for (;; j.attempt++) {
        struct SlotGuard {
            std::vector<int>& slots;
            int slot = -1;
            ~SlotGuard() {
                if (slot >= 0) std::erase(slots, slot);
            }
        } guard{prefilling_slots_};
        try {
            gen_.chat.next = j.mark, gen_.select_slot(j.prompt, busy);
            prefilling_slots_.push_back(guard.slot = gen_.backend().slot());
            j.live_t0 = tona::progress::now(), tona::progress::prefill(0, 0), j.live_state = 1;
            const backend::ScopedPrefillAbort stop(gen_.backend(), [&j] { return j.cancel.load(); });
            j.info = prefill_with_images(j);
            return true;
        } catch (const SlotUnavailable&) {
            return requeue_job(j), false;
        } catch (const std::exception& e) {
            if (prefill_failed(j, e, guard.slot >= 0)) continue;
            return false;
        }
    }
}

void Engine::admit(std::shared_ptr<Job> jp) {
    Job& j = *jp;
    // Cancelled in the queue: nothing was touched, so no recover (it would discard the running conversation)
    if (j.cancel) return j.error = "cancelled", close(j);
    const std::vector<int> busy = busy_slots();
    int best = 3;
    for (const auto& a : act_) best = std::min(best, a->job->prio());
    struct RestoreYield {
        Generator& g;
        std::function<void(double)> prev;
        double prev_budget;
        ~RestoreYield() {
            g.set_yield(std::move(prev));
            g.set_slice_budget(prev_budget);
        }
    } restore{gen_, gen_.take_yield(), gen_.slice_budget_ms()};
    install_yield(j, best);
    if (interleave_ && !explicit_yield_ms_ && !act_.empty())
        gen_.set_slice_budget(interleave_slice_budget_ms(yield_ms_, false, act_.size(), 1));
    if (!prefill_job(j, busy)) return;
    if (j.warm) return finish_warm(j);
    start_generation(std::move(jp));
}

// Emits a decoded token to the job: stop sequences end the stream, incomplete UTF-8 and a possible start of a stop
// sequence are held back. false ends the generation.
bool Engine::on_token(Act& a, int32_t t) {
    const int32_t think_end = gen_.think_end_token();
    Job& j = *a.job;
    if (j.cancel) return false;
    j.live_out = ++j.out_tokens;
    if (a.in_think) t == think_end ? (void)(a.in_think = false) : (void)j.think_tokens++;
    std::string& pend = a.pend;
    const std::string piece = tok_.decode(t);
    pend += piece;
    size_t stop_index = 0;
    if (const size_t p = find_new_stop(pend, piece.size(), a.hold, j.stops, stop_index); p != std::string::npos) {
        j.push(pend.substr(0, p));
        pend.clear();
        j.stop_seq = j.stops[stop_index];
        a.hit = true;
        return false;
    }
    const size_t hold = a.hold;
    size_t n = utf8_complete(pend);
    n = n > (hold ? hold - 1 : 0) ? n - (hold ? hold - 1 : 0) : 0;
    n = utf8_complete(pend.substr(0, n));
    if (n) j.push(pend.substr(0, n)), pend.erase(0, n);
    return true;
}

void Engine::start_generation(std::shared_ptr<Job> jp) {
    auto a = std::make_unique<Act>();
    Job& j = *jp;
    a->job = std::move(jp);
    j.live_out = 0;
    j.live_t0 = tona::progress::now();
    j.live_state = 2;
    {
        std::lock_guard lk(j.mu);
        j.started = true;
    }
    j.cv.notify_all();
    const int room = (int)(gen_.max_ctx() - (int64_t)j.prompt.size() - 4);
    const int max_tokens = std::max(1, std::min(j.max_tokens, room));
    cap_think_budget(j, max_tokens, gen_.writes_think_open());
    for (const auto& s : j.stops) a->hold = std::max(a->hold, s.size());
    a->in_think = j.thinking;
    a->t0 = std::chrono::steady_clock::now();
    a->resumed_at = a->t0;
    a->resume_passes = 0;
    a->s0 = gen_.backend().stats();
    Act* ap = a.get();
    if (j.smp.logprobs >= 0) j.smp.logprob_sink = [this, &j](const TokenLogprob& t) { log_token(j, t); };
    a->st = gen_.begin(max_tokens, [this, ap](int32_t t) { return on_token(*ap, t); }, j.smp, weight(j));
    act_.push_back(std::move(a));
}

}  // namespace tona::server
