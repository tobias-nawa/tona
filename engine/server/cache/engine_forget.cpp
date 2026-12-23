// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deleting a chat: its requests end, then its stash entries, slots and files go (#1644)
#include <algorithm>

#include "server/engine.h"

namespace tona::server {

struct Engine::ForgetReq {
    uint64_t tag = 0;
    bool all = false;
    std::mutex mu;
    std::condition_variable cv;
    std::optional<ForgetCounts> done;
};

namespace {

bool holds(const Job& j, uint64_t tag, bool all) {
    return all || std::find(j.mark.tags.begin(), j.mark.tags.end(), tag) != j.mark.tags.end();
}

}  // namespace

std::optional<ForgetCounts> Engine::forget(uint64_t tag, bool all, std::chrono::milliseconds wait) {
    auto req = std::make_shared<ForgetReq>();
    req->tag = tag, req->all = all;
    {
        std::lock_guard lk(mu_);
        forgets_.push_back(req);
    }
    cv_.notify_all();
    std::unique_lock lk(req->mu);
    req->cv.wait_for(lk, wait, [&] { return req->done.has_value(); });
    return req->done;
}

// Engine thread, between two passes: the requests of the chat are cancelled; once none runs, the rest is removed
void Engine::serve_forgets() {
    std::vector<std::shared_ptr<ForgetReq>> todo;
    {
        std::lock_guard lk(mu_);
        todo = forgets_;
        for (const auto& r : todo) {
            for (const auto& j : q_)
                if (holds(*j, r->tag, r->all)) j->cancel = true;
            for (const auto& j : cur_)
                if (holds(*j, r->tag, r->all)) j->cancel = true;
        }
    }
    for (const auto& r : todo) {
        {
            std::lock_guard lk(mu_);
            const auto running = [&](const std::shared_ptr<Job>& j) { return holds(*j, r->tag, r->all); };
            if (std::any_of(cur_.begin(), cur_.end(), running) || std::any_of(q_.begin(), q_.end(), running)) continue;
        }
        const ForgetCounts n = gen_.forget(r->tag, r->all, busy_slots());
        {
            std::lock_guard lk(mu_);
            std::erase(forgets_, r);
        }
        std::lock_guard lk(r->mu);
        r->done = n;
        r->cv.notify_all();
    }
}

}  // namespace tona::server
