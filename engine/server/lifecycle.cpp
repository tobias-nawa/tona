// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/lifecycle.h"

#include <algorithm>
#include <exception>
#include <utility>

namespace tona::server {

namespace {

enum class GroupActivity { Idle, TransientBusy, Loaded, Exiting };

bool is_slot_busy(const IdleExitSnapshot& s) {
    return s.state != ModelState::Unloaded || s.active_leases > 0 || s.waiting_requesters > 0;
}

GroupActivity classify_group(const std::vector<IdleExitSnapshot>& snaps, bool& any_unloaded,
                             ModelLifecycle::Clock::time_point& max_unloaded) {
    GroupActivity act = GroupActivity::Idle;
    for (const IdleExitSnapshot& s : snaps) {
        if (s.state == ModelState::Exiting) return GroupActivity::Exiting;
        if (s.state == ModelState::Loaded) {
            act = GroupActivity::Loaded;
        } else if (act == GroupActivity::Idle && is_slot_busy(s)) {
            act = GroupActivity::TransientBusy;
        }
        if (s.unloads > 0) any_unloaded = true;
        max_unloaded = std::max(max_unloaded, s.unloaded_since);
    }
    return act;
}

}  // namespace

std::optional<ModelLifecycle::Clock::duration> group_idle_exit_wait(const std::vector<IdleExitSnapshot>& snaps,
                                                                    std::chrono::milliseconds idle_exit,
                                                                    ModelLifecycle::Clock::time_point now) {
    if (idle_exit.count() < 0 || snaps.empty()) return std::nullopt;
    bool any_unloaded = false;
    auto max_unloaded = snaps.front().unloaded_since;
    const GroupActivity act = classify_group(snaps, any_unloaded, max_unloaded);
    if (act == GroupActivity::Exiting) return std::nullopt;
    if (act != GroupActivity::Idle) {
        if (idle_exit.count() > 0) return std::min<ModelLifecycle::Clock::duration>(idle_exit, std::chrono::seconds(1));
        // Loaded slots run their own timer on unload; transient Loading/Unloading re-checks once settled.
        if (act == GroupActivity::Loaded) return std::nullopt;
        return std::chrono::milliseconds(50);
    }
    if (idle_exit.count() == 0)
        return any_unloaded ? std::optional(ModelLifecycle::Clock::duration::zero()) : std::nullopt;
    const auto deadline = max_unloaded + idle_exit;
    return now < deadline ? (deadline - now) : ModelLifecycle::Clock::duration::zero();
}

const char* model_state_name(ModelState s) {
    switch (s) {
        case ModelState::Unloaded:
            return "unloaded";
        case ModelState::Loading:
            return "loading";
        case ModelState::Loaded:
            return "loaded";
        case ModelState::Unloading:
            return "unloading";
        case ModelState::Exiting:
            return "exiting";
    }
    return "unknown";
}

ModelLifecycle::Lease::Lease(Lease&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), pin_(std::move(other.pin_)) {}

ModelLifecycle::Lease& ModelLifecycle::Lease::operator=(Lease&& other) noexcept {
    if (this != &other) {
        release();
        owner_ = std::exchange(other.owner_, nullptr);
        pin_ = std::move(other.pin_);
    }
    return *this;
}

ModelLifecycle::Lease::~Lease() { release(); }

void ModelLifecycle::Lease::release() {
    auto keep = std::move(pin_);
    if (ModelLifecycle* o = std::exchange(owner_, nullptr)) o->release_lease();
}

ModelLifecycle::ModelLifecycle(LifecycleConfig cfg, LoadFn load_fn, UnloadFn unload_fn, ExitFn exit_fn,
                               CanExitFn can_exit_fn)
    : cfg_(cfg),
      load_fn_(std::move(load_fn)),
      unload_fn_(std::move(unload_fn)),
      exit_fn_(std::move(exit_fn)),
      can_exit_fn_(std::move(can_exit_fn)),
      idle_since_(Clock::now()),
      unloaded_since_(idle_since_),
      timer_th_([this] { timer_loop(); }) {}

ModelLifecycle::~ModelLifecycle() {
    shutdown();
    if (timer_th_.joinable()) timer_th_.join();
}

void ModelLifecycle::release_lease() {
    {
        std::lock_guard lk(mu_);
        active_leases_--;
        if (active_leases_ == 0) idle_since_ = Clock::now();
    }
    cv_.notify_all();
}

ModelLifecycle::Lease ModelLifecycle::try_lease(bool respect_drain) {
    std::lock_guard lk(mu_);
    if (stop_ || state_ != ModelState::Loaded || (respect_drain && unload_when_idle_)) return {};
    active_leases_++;
    return Lease(this);
}

void ModelLifecycle::run_load_locked(std::unique_lock<std::mutex>& lk) {
    state_ = ModelState::Loading;
    swapped_out_ = false;
    exit_retry_at_.reset();
    exit_deferred_ = false;
    last_error_.clear();
    cv_.notify_all();
    lk.unlock();
    std::string err;
    try {
        if (load_fn_) load_fn_();
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "unknown load error";
    }
    lk.lock();
    load_epoch_++;
    if (err.empty()) {
        state_ = ModelState::Loaded;
        loads_++;
        idle_since_ = Clock::now();
    } else {
        state_ = ModelState::Unloaded;
        unloaded_since_ = Clock::now();
        last_error_ = std::move(err);
    }
    cv_.notify_all();
}

void ModelLifecycle::run_unload_locked(std::unique_lock<std::mutex>& lk) {
    state_ = ModelState::Unloading;
    unload_when_idle_ = false;
    cv_.notify_all();
    lk.unlock();
    try {
        if (unload_fn_) unload_fn_();
    } catch (...) {  // NOLINT(bugprone-empty-catch) best-effort teardown
    }
    lk.lock();
    state_ = ModelState::Unloaded;
    unloads_++;
    unloaded_since_ = Clock::now();
    exit_retry_at_.reset();
    exit_deferred_ = false;
    cv_.notify_all();
}

bool ModelLifecycle::wait_busy_state_locked(std::unique_lock<std::mutex>& lk, bool trigger_load, bool wait_if_loading,
                                            LeaseResult& out) {
    if (state_ == ModelState::Loaded) {
        if (!trigger_load) return out = {Lease{}, ModelState::Unloading, {}}, true;
        cv_.wait(lk, [&] { return stop_ || state_ != ModelState::Loaded || !unload_when_idle_; });
        return false;
    }
    if (state_ == ModelState::Loading) {
        if (!wait_if_loading) return out = {Lease{}, ModelState::Loading, {}}, true;
        const uint64_t epoch = load_epoch_;
        cv_.wait(lk, [&] { return stop_ || state_ != ModelState::Loading || load_epoch_ != epoch; });
        if (state_ == ModelState::Unloaded) return out = {Lease{}, ModelState::Unloaded, last_error_}, true;
        return false;
    }
    if (!trigger_load) return out = {Lease{}, ModelState::Unloading, {}}, true;
    cv_.wait(lk, [&] { return stop_ || state_ != ModelState::Unloading; });
    return false;
}

bool ModelLifecycle::step_acquire_locked(std::unique_lock<std::mutex>& lk, bool trigger_load, bool wait_if_loading,
                                         bool& tried_load, LeaseResult& out) {
    if (stop_ || state_ == ModelState::Exiting) return out = {Lease{}, ModelState::Exiting, "server is exiting"}, true;
    if (state_ == ModelState::Loaded && !unload_when_idle_) {
        active_leases_++;
        return out = {Lease(this), ModelState::Loaded, {}}, true;
    }
    if (state_ != ModelState::Unloaded) return wait_busy_state_locked(lk, trigger_load, wait_if_loading, out);
    if (!trigger_load || tried_load) return out = {Lease{}, ModelState::Unloaded, last_error_}, true;
    tried_load = true;
    run_load_locked(lk);
    return false;
}

ModelLifecycle::LeaseResult ModelLifecycle::acquire_lease(bool trigger_load, bool wait_if_loading) {
    std::unique_lock lk(mu_);
    struct WaitGuard {
        int& count;
        std::condition_variable& cv;
        ~WaitGuard() {
            count--;
            cv.notify_all();
        }
    };
    waiting_requesters_++;
    const WaitGuard guard{waiting_requesters_, cv_};
    bool tried_load = false;
    LeaseResult out;
    while (!step_acquire_locked(lk, trigger_load, wait_if_loading, tried_load, out)) {
    }
    return out;
}

std::string ModelLifecycle::load_now() {
    auto res = acquire_lease(true, true);
    if (res) return {};
    return res.error.empty() ? std::string("cannot load model in state ") + model_state_name(res.state) : res.error;
}

bool ModelLifecycle::request_unload() {
    std::unique_lock lk(mu_);
    if (stop_ || state_ == ModelState::Exiting || state_ == ModelState::Unloaded) return true;
    if (state_ == ModelState::Unloading) {
        cv_.wait(lk, [&] { return stop_ || state_ != ModelState::Unloading; });
        return state_ == ModelState::Unloaded;
    }
    if (state_ == ModelState::Loading || active_leases_ > 0) {
        unload_when_idle_ = true;
        cv_.notify_all();
        return false;
    }
    run_unload_locked(lk);
    return true;
}

void ModelLifecycle::schedule_unload() {
    {
        std::lock_guard lk(mu_);
        if (stop_ || state_ == ModelState::Exiting || state_ == ModelState::Unloaded || state_ == ModelState::Unloading)
            return;
        unload_when_idle_ = true;
    }
    cv_.notify_all();
}

bool ModelLifecycle::drain_and_unload() {
    std::unique_lock lk(mu_);
    if (stop_ || state_ == ModelState::Exiting) return false;
    if (state_ == ModelState::Unloaded) return true;
    swapped_out_ = true;
    unload_when_idle_ = true;
    cv_.notify_all();
    while (!stop_ && state_ != ModelState::Exiting && state_ != ModelState::Unloaded) {
        if (state_ == ModelState::Loaded && active_leases_ == 0) {
            run_unload_locked(lk);
            break;
        }
        cv_.wait(lk, [&] {
            return stop_ || state_ == ModelState::Exiting || state_ == ModelState::Unloaded ||
                   (state_ == ModelState::Loaded && active_leases_ == 0);
        });
    }
    return state_ == ModelState::Unloaded;
}

void ModelLifecycle::drain_unload_and_shutdown() {
    {
        std::unique_lock lk(mu_);
        stop_ = true;
        swapped_out_ = true;
        unload_when_idle_ = true;
        cv_.notify_all();
        while (true) {
            cv_.wait(lk, [&] {
                return state_ != ModelState::Loading && state_ != ModelState::Unloading && active_leases_ == 0;
            });
            if (state_ == ModelState::Loaded) {
                run_unload_locked(lk);
                continue;
            }
            if (waiting_requesters_ > 0) {
                cv_.wait(lk, [&] { return waiting_requesters_ == 0; });
                continue;
            }
            break;
        }
        state_ = ModelState::Exiting;
    }
    cv_.notify_all();
}

void ModelLifecycle::shutdown() {
    {
        std::unique_lock lk(mu_);
        stop_ = true;
        unload_when_idle_ = true;
        cv_.notify_all();
        cv_.wait(lk, [&] {
            return state_ != ModelState::Loading && state_ != ModelState::Unloading && waiting_requesters_ == 0 &&
                   active_leases_ == 0;
        });
        state_ = ModelState::Exiting;
    }
    cv_.notify_all();
}

LifecycleSnapshot ModelLifecycle::snapshot() const {
    std::lock_guard lk(mu_);
    return {state_, active_leases_, loads_, unloads_, unload_when_idle_, last_error_};
}

IdleExitSnapshot ModelLifecycle::idle_exit_snapshot() const {
    std::lock_guard lk(mu_);
    return {state_, active_leases_, waiting_requesters_, unloads_, unloaded_since_};
}

ModelState ModelLifecycle::state() const {
    std::lock_guard lk(mu_);
    return state_;
}

bool ModelLifecycle::unload_timer_armed_locked() const {
    return state_ == ModelState::Loaded && active_leases_ == 0 && waiting_requesters_ == 0 &&
           cfg_.idle_unload.count() > 0;
}

bool ModelLifecycle::exit_timer_armed_locked() const {
    if (state_ != ModelState::Unloaded || waiting_requesters_ > 0 || swapped_out_ || exit_deferred_) return false;
    if (exit_retry_at_.has_value()) return true;
    return cfg_.idle_exit.count() > 0;
}

bool ModelLifecycle::should_idle_unload_locked(Clock::time_point now) const {
    if (state_ != ModelState::Loaded || active_leases_ > 0) return false;
    if (unload_when_idle_) return true;
    if (waiting_requesters_ > 0) return false;
    return cfg_.idle_unload.count() > 0 && now >= idle_since_ + cfg_.idle_unload;
}

bool ModelLifecycle::should_idle_exit_locked(Clock::time_point now) const {
    if (state_ != ModelState::Unloaded || waiting_requesters_ > 0 || cfg_.idle_exit.count() < 0 || swapped_out_ ||
        exit_deferred_)
        return false;
    if (exit_retry_at_.has_value()) return now >= *exit_retry_at_;
    if (cfg_.idle_exit.count() == 0) return unloads_ > 0;
    return now >= unloaded_since_ + cfg_.idle_exit;
}

bool ModelLifecycle::try_idle_exit_locked(std::unique_lock<std::mutex>& lk, Clock::time_point now) {
    if (can_exit_fn_) {
        const uint64_t epoch = load_epoch_;
        const int64_t unloads = unloads_;
        lk.unlock();
        const auto wait = can_exit_fn_(now);
        lk.lock();
        if (stop_ || load_epoch_ != epoch || unloads_ != unloads || state_ != ModelState::Unloaded ||
            waiting_requesters_ > 0 || swapped_out_) {
            return false;
        }
        if (!wait.has_value()) {
            exit_retry_at_.reset();
            exit_deferred_ = true;
            return false;
        }
        if (wait->count() > 0) {
            exit_retry_at_ = Clock::now() + *wait;
            return false;
        }
        exit_retry_at_.reset();
        if (!should_idle_exit_locked(Clock::now())) return false;
    }
    state_ = ModelState::Exiting;
    stop_ = true;
    cv_.notify_all();
    lk.unlock();
    if (exit_fn_) exit_fn_();
    return true;
}

void ModelLifecycle::wait_until_next_event(std::unique_lock<std::mutex>& lk) {
    if (unload_timer_armed_locked()) {
        const auto deadline = idle_since_ + cfg_.idle_unload;
        cv_.wait_until(lk, deadline, [&] { return stop_ || !unload_timer_armed_locked() || unload_when_idle_; });
        return;
    }
    if (exit_timer_armed_locked()) {
        const auto deadline = exit_retry_at_.value_or(unloaded_since_ + cfg_.idle_exit);
        cv_.wait_until(lk, deadline,
                       [&] { return stop_ || !exit_timer_armed_locked() || should_idle_unload_locked(Clock::now()); });
        return;
    }
    cv_.wait(lk, [&] {
        const auto now = Clock::now();
        return stop_ || should_idle_unload_locked(now) || should_idle_exit_locked(now) || unload_timer_armed_locked() ||
               exit_timer_armed_locked();
    });
}

void ModelLifecycle::timer_loop() {
    std::unique_lock lk(mu_);
    while (!stop_) {
        const auto now = Clock::now();
        if (should_idle_unload_locked(now)) {
            run_unload_locked(lk);
            continue;
        }
        if (should_idle_exit_locked(now)) {
            if (try_idle_exit_locked(lk, now)) return;
            continue;
        }
        wait_until_next_event(lk);
    }
}

}  // namespace tona::server
