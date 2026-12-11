// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Model scheduler coordinating GPU ownership between coding agent harnesses and tona-app (#67).
// Pure host coordinator: derives co-residency from continuous VRAM/RAM formulas, queues coding requests with
// keepalive callbacks while tona-app holds the GPU, and supports explicit yield and idle auto-return.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "third_party/nlohmann/json.hpp"

namespace tona::server {

enum class GpuOwner { None, Coding, App };

const char* gpu_owner_name(GpuOwner owner);

struct HardwareBudget {
    int64_t vram_total_bytes = 0;
    int64_t ram_total_bytes = 0;
    bool unified = false;
};

struct ModelFootprint {
    int64_t vram_bytes = 0;
    int64_t ram_bytes = 0;
};

// Continuous Rule 9 co-residency check: true when both models fit concurrently inside VRAM and RAM budgets after
// reserving proportional desktop and OS headroom.
bool can_co_reside(const HardwareBudget& hw, const ModelFootprint& a, const ModelFootprint& b);
// True when all configured model slots fit concurrently inside VRAM and RAM budgets.
bool can_co_reside_all(const HardwareBudget& hw, const std::vector<ModelFootprint>& slots);

// Extracts HardwareBudget from system_status() JSON (vram_total, ram.total, unified).
HardwareBudget hardware_budget_from_status(const nlohmann::json& sys_status);

struct SchedulerConfig {
    static constexpr int64_t kDefaultAutoReturnS = 30;
    static constexpr int64_t kDefaultKeepaliveMs = 5000;

    std::chrono::milliseconds auto_return{kDefaultAutoReturnS * 1000};
    std::chrono::milliseconds keepalive_interval{kDefaultKeepaliveMs};
    int co_resident_override = -1;  // -1: formula, 0: force exclusive, 1: force co-resident

    // Reads TONA_SCHEDULER_RETURN_S (default 30, 0 disables) and TONA_SCHEDULER_CO_RESIDENT (0|1).
    static SchedulerConfig from_env();
};

struct SchedulerSnapshot {
    bool co_resident = false;
    GpuOwner owner = GpuOwner::None;
    std::string owner_model;
    bool coding_active = false;
    int coding_waiting = 0;
    double waiting_since_s = 0.0;
    std::string waiting_model;
    int64_t auto_return_s = SchedulerConfig::kDefaultAutoReturnS;
};

class ModelScheduler {
public:
    using Clock = std::chrono::steady_clock;

    enum class WaitResult { Acquired, Cancelled, Shutdown };

    class AppGuard {
    public:
        AppGuard() = default;
        explicit AppGuard(ModelScheduler* owner);
        AppGuard(AppGuard&& other) noexcept;
        AppGuard& operator=(AppGuard&& other) noexcept;
        AppGuard(const AppGuard&) = delete;
        AppGuard& operator=(const AppGuard&) = delete;
        ~AppGuard();

        void release();

    private:
        ModelScheduler* owner_ = nullptr;
    };

    explicit ModelScheduler(SchedulerConfig cfg = SchedulerConfig::from_env());
    ~ModelScheduler();
    ModelScheduler(const ModelScheduler&) = delete;
    ModelScheduler& operator=(const ModelScheduler&) = delete;

    void configure(SchedulerConfig cfg);
    void update_co_residency(const HardwareBudget& hw, const ModelFootprint& coding_fp, const ModelFootprint& app_fp);
    void update_co_residency(const HardwareBudget& hw, const std::vector<ModelFootprint>& footprints);
    void set_co_resident(bool on);
    bool co_resident() const;

    GpuOwner owner() const;
    void set_owner(GpuOwner owner, std::string model = {});
    std::string last_coding_model() const;
    void record_coding_model(std::string model);

    // True when a tona-app chat request must be refused with 409 coding_active until the user confirms.
    bool should_block_app(bool coding_active, bool force) const;
    // True when a coding request must wait for tona-app to yield or auto-return the GPU.
    bool should_hold_coding() const;

    // Marks the GPU as owned by tona-app for the lifetime of the returned guard.
    AppGuard enter_app(std::string model);

    // Holds a coding agent request while tona-app owns the GPU, invoking keepalive() every keepalive_interval so SSE
    // harnesses never time out. Returns Cancelled if keepalive() returns false.
    WaitResult wait_coding_turn(const std::string& model, const std::function<bool()>& keepalive);

    // Explicitly hands GPU ownership back to coding agents, waking all queued coding requests immediately.
    // Returns the number of coding requests that were waiting when yield was triggered.
    int yield_to_coding();

    SchedulerSnapshot snapshot(bool coding_active) const;
    void shutdown();

private:
    void leave_app();
    bool auto_return_armed_locked() const;
    bool coding_blocked_locked() const;
    void pop_waiter_locked();
    void claim_coding_locked(const std::string& model);
    void ensure_watcher_locked();
    void run_watcher();

    mutable std::mutex mu_;
    std::condition_variable cv_;
    SchedulerConfig cfg_;
    bool co_resident_ = false;
    GpuOwner owner_ = GpuOwner::None;
    std::string owner_model_;
    std::string last_coding_model_;
    int active_app_requests_ = 0;
    Clock::time_point app_idle_since_{};
    int coding_waiting_ = 0;
    Clock::time_point first_wait_at_{};
    std::string waiting_model_;
    bool shutdown_ = false;
    std::thread watcher_;
};

nlohmann::json scheduler_json(const SchedulerSnapshot& snap);

}  // namespace tona::server
