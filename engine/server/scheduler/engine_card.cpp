// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The card for the page reader: its calls run on the engine thread, between two passes, and only when no chat runs or
// waits. The device memory it borrows (Backend::lend_scratch) goes back before a chat is admitted.
#include <thread>

#include "server/engine.h"

namespace tona::server {

struct Engine::CardCall {
    std::function<void(backend::Backend&)> fn;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false, ran = false;
    std::exception_ptr error;
};

bool Engine::run_on_card(const std::function<void(backend::Backend&)>& fn) {
    auto call = std::make_shared<CardCall>();
    call->fn = fn;
    {
        std::lock_guard lk(mu_);
        if (quit_) return false;
        card_calls_.push_back(call);
    }
    cv_.notify_all();
    std::unique_lock lk(call->mu);
    call->cv.wait(lk, [&] { return call->done; });
    if (call->error) std::rethrow_exception(call->error);
    return call->ran;
}

void Engine::on_chat_waiting(std::function<void()> drop) {
    std::lock_guard lk(mu_);
    chat_waiting_hook_ = std::move(drop);
}

bool Engine::wait_no_chat(std::chrono::milliseconds max) {
    const auto end = std::chrono::steady_clock::now() + max;
    for (;;) {
        {
            std::lock_guard lk(mu_);
            if (!chat_busy_locked()) return true;
            if (quit_) return false;
        }
        if (std::chrono::steady_clock::now() >= end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

// Engine thread, once per turn of the loop, before any chat is admitted: the calls run when no chat is there; a chat
// that is there refuses them and makes the borrower give its memory back. False: no chat was there, so the memory may
// still be borrowed and this turn must not admit one that arrived since.
bool Engine::serve_card_calls() {
    std::vector<std::shared_ptr<CardCall>> todo;
    std::function<void()> hook;
    bool busy = false;
    {
        std::lock_guard lk(mu_);
        todo.swap(card_calls_);
        busy = chat_busy_locked() || quit_;
        if (!busy) chat_flag_.store(false, std::memory_order_release);
        if (busy) hook = chat_waiting_hook_;
    }
    for (const auto& c : todo) {
        if (!busy) {
            try {
                c->fn(gen_.backend());
                c->ran = true;
            } catch (...) {
                c->error = std::current_exception();
            }
        }
        {
            std::lock_guard lk(c->mu);
            c->done = true;
        }
        c->cv.notify_all();
    }
    if (hook) hook();
    if (hook) card_loaned_ = false;  // the hook gave the loan back
    return busy;
}

}  // namespace tona::server
