// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Which conversation is parked for a waiting request, when it is resumed, and who gives up rows to whom when two share
// one cache (backend::Backend::kv_blocker). The turn of a conversation follows the measured switch time.
#include <algorithm>
#include <chrono>

#include "base/progress.h"
#include "core/memory/priority.h"
#include "server/engine.h"
#include "server/routes/http_util.h"

namespace tona::server {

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
    return turn_over(v) ? best : -1;
}

// The conversation has had its turn: one pass at least, the shortest answer finished, the turn time held
bool Engine::turn_over(const Act& v) const {
    if (v.st->passes <= v.resume_passes) return false;
    if (!quantum_fixed_ && v.st->gen_tokens - v.resume_tokens < kShortAnswerTokens) return false;
    const auto held_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - v.resumed_at).count();
    return held_ms >= turn_ms();
}

// The fixed quantum, or the shortest turn that keeps the measured switch below its share of the time
int64_t Engine::turn_ms() const {
    if (quantum_fixed_) return quantum_ms_;
    return static_cast<int64_t>(turn_seconds(turn_policy(backend::priority()), gen_.switch_meter()) * 1e3);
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

int Engine::best_parked_idx() {
    const bool idle = act_.empty() && prefills_.empty();
    const std::vector<int> busy = busy_slots();
    int best = -1;
    for (size_t i = 0; i < parked_.size(); i++) {
        const bool better = best < 0 || parked_[i].act->job->prio() < parked_[best].act->job->prio() ||
                            (parked_[i].act->job->prio() == parked_[best].act->job->prio() &&
                             parked_[i].parked_at < parked_[best].parked_at);
        if (better && (idle || gen_.resume_fits(parked_[i].snap, busy))) best = (int)i;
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
    p.act->resume_tokens = p.act->st->gen_tokens;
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
    if ((int)(act_.size() + prefills_.size()) >= gen_.seqs()) return preempt_for_waiting();
    room_blocked_ = false;
    const bool admitted = admit_with_free_slot();
    // A slot is free but the rows are not: the request waits and the roles decide who is parked, as with one slot
    return room_blocked_ ? preempt_for_waiting() : admitted;
}

void Engine::make_room() {
    std::vector<std::pair<int, int>> dropped;
    for (bool again = true; again;) {
        again = false;
        for (size_t i = 0; i < act_.size() && !again; i++) {
            if (act_[i]->st->done) continue;
            const int v = gen_.room_blocker(*act_[i]->st);
            if (v >= 0) again = resolve_room(i, v, dropped);
        }
    }
}

// true: the situation changed (a conversation left its rows), look again. An idle victim is dropped once per asker: a
// victim that is still named after its drop gave nothing back (a reset slot keeps its first step), and then the asker
// ends, so the loop is bounded by the number of (asker, victim) pairs
bool Engine::resolve_room(size_t asker, int victim_slot, std::vector<std::pair<int, int>>& dropped) {
    Act& a = *act_[asker];
    size_t vi = act_.size();
    for (size_t i = 0; i < act_.size(); i++)
        if (act_[i]->st->slot == victim_slot) vi = i;
    const bool prefilling =
        std::find(prefilling_slots_.begin(), prefilling_slots_.end(), victim_slot) != prefilling_slots_.end();
    const std::pair<int, int> pair{a.st->slot, victim_slot};
    if (vi == act_.size() && !prefilling && std::find(dropped.begin(), dropped.end(), pair) == dropped.end()) {
        dropped.push_back(pair);
        gen_.drop_idle(victim_slot);
        return true;
    }
    if (vi < act_.size() && a.job->prio() <= act_[vi]->job->prio() && park_act(vi)) return true;
    // An asker of a lower role than the one that holds the rows waits parked and comes back when its rows fit
    // (best_parked_idx), unless its own context is full: that answer is over
    if (vi < act_.size() && a.job->prio() > act_[vi]->job->prio() && !gen_.context_full(*a.st) && park_act(asker))
        return true;
    fprintf(stderr, "%s Conversation on slot %d ends at its rows: the other conversation holds the rest\n",
            hms().c_str(), a.st->slot);
    a.st->why = Stop::length, a.st->done = true;
    return false;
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
