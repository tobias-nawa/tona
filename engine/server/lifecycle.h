// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// On-demand model lifecycle: loads the model on first request, unloads it after an idle timeout (or on request) to
// free VRAM, and exits the server process when nothing is loaded. Free of the GPU and GGUF so unit tests exercise
// every transition and race directly.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace tona::server {

enum class ModelState { Unloaded, Loading, Loaded, Unloading, Exiting };

const char* model_state_name(ModelState s);

struct LifecycleConfig {
    // 0: never auto-unload when idle
    std::chrono::milliseconds idle_unload{0};
    // < 0: never auto-exit; 0: exit right after an unload; > 0: exit after staying unloaded this long
    std::chrono::milliseconds idle_exit{-1};
    // true: start Unloaded and load on the first request (or explicit load)
    bool lazy_load = false;
};

struct LifecycleSnapshot {
    ModelState state = ModelState::Unloaded;
    int active_leases = 0;
    int64_t loads = 0;
    int64_t unloads = 0;
    bool unload_pending = false;
    std::string last_error;
};

struct IdleExitSnapshot {
    ModelState state = ModelState::Unloaded;
    int active_leases = 0;
    int waiting_requesters = 0;
    int64_t unloads = 0;
    std::chrono::steady_clock::time_point unloaded_since;
};

class ModelLifecycle {
public:
    using Clock = std::chrono::steady_clock;
    using LoadFn = std::function<void()>;
    using UnloadFn = std::function<void()>;
    using ExitFn = std::function<void()>;
    // Optional pool-wide gate invoked with mu_ unlocked before idle-exit fires.
    // Returns <= 0 when eligible to exit now, > 0 to wait and re-check, or std::nullopt to defer until another unload.
    using CanExitFn = std::function<std::optional<Clock::duration>(Clock::time_point now)>;

    // Holds one active request lease; prevents unloading while alive.
    class Lease {
    public:
        Lease() = default;
        Lease(Lease&& other) noexcept;
        Lease& operator=(Lease&& other) noexcept;
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease();

        explicit operator bool() const { return owner_ != nullptr; }
        void release();
        // Keeps the owning object (such as ModelSlot) alive until after release_lease() completes.
        void pin(std::shared_ptr<const void> owner_pin) { pin_ = std::move(owner_pin); }

    private:
        friend class ModelLifecycle;
        explicit Lease(ModelLifecycle* owner) : owner_(owner) {}
        ModelLifecycle* owner_ = nullptr;
        std::shared_ptr<const void> pin_;
    };

    struct LeaseResult {
        Lease lease;
        ModelState state = ModelState::Unloaded;
        std::string error;
        explicit operator bool() const { return static_cast<bool>(lease); }
    };

    ModelLifecycle(LifecycleConfig cfg, LoadFn load_fn, UnloadFn unload_fn, ExitFn exit_fn = {},
                   CanExitFn can_exit_fn = {});
    ~ModelLifecycle();

    ModelLifecycle(const ModelLifecycle&) = delete;
    ModelLifecycle& operator=(const ModelLifecycle&) = delete;

    // Acquire a lease for an incoming request. When trigger_load is true and the model is Unloaded or Unloading, loads
    // (or reloads) on demand and waits until Loaded. When wait_if_loading is false and the model is already Loading,
    // returns immediately with state=Loading.
    LeaseResult acquire_lease(bool trigger_load = true, bool wait_if_loading = true);

    // Non-blocking lease: succeeds only if already Loaded (used by /status, /health, /v1/models). When respect_drain is
    // true, also refuses new leases while an unload/swap drain is pending.
    Lease try_lease(bool respect_drain = false);

    // Load synchronously if Unloaded (e.g. eager startup or POST /admin/load). Empty string on success, else error.
    std::string load_now();

    // Request an unload (e.g. POST /admin/unload). Unloads synchronously and returns true if idle and Loaded (or
    // already Unloaded). If requests are active, schedules an unload once the last lease ends and returns false.
    bool request_unload();

    // Schedule an asynchronous unload on the lifecycle timer thread once idle (safe to call from Engine::loop()).
    void schedule_unload();

    // Drain active leases and synchronously unload this slot for an exclusive model swap. Suppresses idle-exit
    // triggered by this eviction so swapping models never exits the server. Returns true when Unloaded.
    bool drain_and_unload();

    // Atomically block new loads/leases, drain active leases (or wait out an in-flight load), unload VRAM, and enter
    // Exiting so concurrent co-resident callers cannot reload a removed slot between unload and shutdown.
    void drain_unload_and_shutdown();

    // Stop the background timer and block new loads without calling exit_fn.
    void shutdown();

    LifecycleSnapshot snapshot() const;
    IdleExitSnapshot idle_exit_snapshot() const;
    ModelState state() const;
    const LifecycleConfig& config() const { return cfg_; }
    bool on_demand_enabled() const {
        return cfg_.lazy_load || cfg_.idle_unload.count() > 0 || cfg_.idle_exit.count() >= 0;
    }

private:
    void release_lease();
    void timer_loop();
    bool try_idle_exit_locked(std::unique_lock<std::mutex>& lk, Clock::time_point now);
    void wait_until_next_event(std::unique_lock<std::mutex>& lk);
    void run_load_locked(std::unique_lock<std::mutex>& lk);
    void run_unload_locked(std::unique_lock<std::mutex>& lk);
    bool wait_busy_state_locked(std::unique_lock<std::mutex>& lk, bool trigger_load, bool wait_if_loading,
                                LeaseResult& out);
    bool step_acquire_locked(std::unique_lock<std::mutex>& lk, bool trigger_load, bool wait_if_loading,
                             bool& tried_load, LeaseResult& out);
    bool unload_timer_armed_locked() const;
    bool exit_timer_armed_locked() const;
    bool should_idle_unload_locked(Clock::time_point now) const;
    bool should_idle_exit_locked(Clock::time_point now) const;

    const LifecycleConfig cfg_;
    LoadFn load_fn_;
    UnloadFn unload_fn_;
    ExitFn exit_fn_;
    CanExitFn can_exit_fn_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    ModelState state_ = ModelState::Unloaded;
    int active_leases_ = 0;
    int waiting_requesters_ = 0;
    int64_t loads_ = 0;
    int64_t unloads_ = 0;
    uint64_t load_epoch_ = 0;
    bool unload_when_idle_ = false;
    bool swapped_out_ = false;
    bool exit_deferred_ = false;
    bool stop_ = false;
    Clock::time_point idle_since_;
    Clock::time_point unloaded_since_;
    std::optional<Clock::time_point> exit_retry_at_;
    std::string last_error_;
    std::thread timer_th_;
};

// Evaluates pool-wide idle-exit readiness across lifecycle snapshots for the given idle_exit timeout.
// Returns Clock::duration::zero() when every slot is unloaded/idle and the grace window has elapsed,
// a positive duration when the caller should wait and re-check, or std::nullopt to defer without polling.
std::optional<ModelLifecycle::Clock::duration> group_idle_exit_wait(const std::vector<IdleExitSnapshot>& snaps,
                                                                    std::chrono::milliseconds idle_exit,
                                                                    ModelLifecycle::Clock::time_point now);

}  // namespace tona::server
