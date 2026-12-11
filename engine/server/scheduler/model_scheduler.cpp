// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/scheduler/model_scheduler.h"

#include <algorithm>
#include <utility>

#include "base/env.h"

namespace tona::server {

namespace {

constexpr int64_t kGiB = 1024ll << 20;

int64_t clamp_i64(int64_t v, int64_t lo, int64_t hi) { return std::max(lo, std::min(v, hi)); }

double num_field(const nlohmann::json& obj, const char* key) {
    return obj.is_object() && obj.contains(key) && obj[key].is_number() ? obj[key].get<double>() : -1.0;
}

bool bool_field(const nlohmann::json& obj, const char* key) {
    return obj.is_object() && obj.contains(key) && obj[key].is_boolean() && obj[key].get<bool>();
}

}  // namespace

const char* gpu_owner_name(GpuOwner owner) {
    switch (owner) {
        case GpuOwner::Coding:
            return "coding";
        case GpuOwner::App:
            return "app";
        case GpuOwner::None:
            return "none";
    }
    return "none";
}

bool can_co_reside_all(const HardwareBudget& hw, const std::vector<ModelFootprint>& slots) {
    if (slots.size() < 2 || hw.ram_total_bytes <= 0) return false;
    int64_t need_vram = 0;
    int64_t need_ram = 0;
    for (const ModelFootprint& fp : slots) {
        const int64_t v = std::max<int64_t>(0, fp.vram_bytes);
        const int64_t r = std::max<int64_t>(0, fp.ram_bytes);
        if (v + r <= 0) return false;
        need_vram += v;
        need_ram += r;
    }
    if (hw.unified) {
        // Unified memory shares one pool across CPU, compositor, and GPU: keep 20% headroom (clamped [4, 16] GiB).
        const int64_t reserve = clamp_i64(static_cast<int64_t>(hw.ram_total_bytes * 0.20), 4 * kGiB, 16 * kGiB);
        const int64_t budget = std::max<int64_t>(0, hw.ram_total_bytes - reserve);
        return (need_vram + need_ram) <= budget;
    }
    if (hw.vram_total_bytes <= 0) return false;
    // Discrete GPU: reserve 10% VRAM for desktop compositor ([1, 4] GiB) and 15% RAM for OS ([4, 12] GiB).
    const int64_t vram_reserve = clamp_i64(static_cast<int64_t>(hw.vram_total_bytes * 0.10), 1 * kGiB, 4 * kGiB);
    const int64_t ram_reserve = clamp_i64(static_cast<int64_t>(hw.ram_total_bytes * 0.15), 4 * kGiB, 12 * kGiB);
    const int64_t vram_budget = std::max<int64_t>(0, hw.vram_total_bytes - vram_reserve);
    const int64_t ram_budget = std::max<int64_t>(0, hw.ram_total_bytes - ram_reserve);
    return need_vram <= vram_budget && need_ram <= ram_budget;
}

bool can_co_reside(const HardwareBudget& hw, const ModelFootprint& a, const ModelFootprint& b) {
    return can_co_reside_all(hw, {a, b});
}

HardwareBudget hardware_budget_from_status(const nlohmann::json& sys_status) {
    HardwareBudget hw;
    if (!sys_status.is_object()) return hw;
    if (sys_status.contains("gpu") && sys_status["gpu"].is_object()) {
        const auto& g = sys_status["gpu"];
        const double vt = num_field(g, "vram_total");
        if (vt > 0) hw.vram_total_bytes = static_cast<int64_t>(vt);
        hw.unified = bool_field(g, "unified");
    }
    if (sys_status.contains("ram") && sys_status["ram"].is_object()) {
        const double rt = num_field(sys_status["ram"], "total");
        if (rt > 0) hw.ram_total_bytes = static_cast<int64_t>(rt);
    }
    return hw;
}

SchedulerConfig SchedulerConfig::from_env() {
    SchedulerConfig cfg;
    const int64_t ret_s = std::max<int64_t>(0, tona::env::integer("TONA_SCHEDULER_RETURN_S", kDefaultAutoReturnS));
    cfg.auto_return = std::chrono::seconds(ret_s);
    if (const char* ov = tona::env::text("TONA_SCHEDULER_CO_RESIDENT")) {
        if (std::string(ov) == "1") cfg.co_resident_override = 1;
        if (std::string(ov) == "0") cfg.co_resident_override = 0;
    }
    return cfg;
}

ModelScheduler::AppGuard::AppGuard(ModelScheduler* owner) : owner_(owner) {}

ModelScheduler::AppGuard::AppGuard(AppGuard&& other) noexcept : owner_(std::exchange(other.owner_, nullptr)) {}

ModelScheduler::AppGuard& ModelScheduler::AppGuard::operator=(AppGuard&& other) noexcept {
    if (this != &other) {
        release();
        owner_ = std::exchange(other.owner_, nullptr);
    }
    return *this;
}

ModelScheduler::AppGuard::~AppGuard() { release(); }

void ModelScheduler::AppGuard::release() {
    if (ModelScheduler* o = std::exchange(owner_, nullptr)) o->leave_app();
}

ModelScheduler::ModelScheduler(SchedulerConfig cfg) : cfg_(cfg) {
    if (cfg_.co_resident_override == 1) co_resident_ = true;
}

ModelScheduler::~ModelScheduler() { shutdown(); }

void ModelScheduler::configure(SchedulerConfig cfg) {
    std::lock_guard<std::mutex> lock(mu_);
    cfg_ = cfg;
    if (cfg_.co_resident_override == 1) co_resident_ = true;
    if (cfg_.co_resident_override == 0) co_resident_ = false;
    cv_.notify_all();
}

void ModelScheduler::update_co_residency(const HardwareBudget& hw, const ModelFootprint& coding_fp,
                                         const ModelFootprint& app_fp) {
    update_co_residency(hw, std::vector<ModelFootprint>{coding_fp, app_fp});
}

void ModelScheduler::update_co_residency(const HardwareBudget& hw, const std::vector<ModelFootprint>& footprints) {
    std::lock_guard<std::mutex> lock(mu_);
    if (cfg_.co_resident_override >= 0) {
        co_resident_ = cfg_.co_resident_override == 1;
    } else {
        co_resident_ = can_co_reside_all(hw, footprints);
    }
    if (co_resident_) cv_.notify_all();
}

void ModelScheduler::set_co_resident(bool on) {
    std::lock_guard<std::mutex> lock(mu_);
    co_resident_ = on;
    if (co_resident_) cv_.notify_all();
}

bool ModelScheduler::co_resident() const {
    std::lock_guard<std::mutex> lock(mu_);
    return co_resident_;
}

GpuOwner ModelScheduler::owner() const {
    std::lock_guard<std::mutex> lock(mu_);
    return owner_;
}

void ModelScheduler::set_owner(GpuOwner owner, std::string model) {
    std::lock_guard<std::mutex> lock(mu_);
    owner_ = owner;
    owner_model_ = std::move(model);
    if (owner_ == GpuOwner::Coding && !owner_model_.empty()) last_coding_model_ = owner_model_;
    if (owner_ == GpuOwner::App && active_app_requests_ == 0) app_idle_since_ = Clock::now();
    cv_.notify_all();
}

std::string ModelScheduler::last_coding_model() const {
    std::lock_guard<std::mutex> lock(mu_);
    return last_coding_model_;
}

void ModelScheduler::record_coding_model(std::string model) {
    if (model.empty()) return;
    std::lock_guard<std::mutex> lock(mu_);
    last_coding_model_ = std::move(model);
}

bool ModelScheduler::should_block_app(bool coding_active, bool force) const {
    std::lock_guard<std::mutex> lock(mu_);
    return !co_resident_ && coding_active && !force;
}

bool ModelScheduler::should_hold_coding() const {
    std::lock_guard<std::mutex> lock(mu_);
    return !co_resident_ && owner_ == GpuOwner::App;
}

ModelScheduler::AppGuard ModelScheduler::enter_app(std::string model) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        owner_ = GpuOwner::App;
        if (!model.empty()) owner_model_ = std::move(model);
        active_app_requests_++;
        app_idle_since_ = {};
    }
    cv_.notify_all();
    return AppGuard(this);
}

void ModelScheduler::leave_app() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (active_app_requests_ > 0) active_app_requests_--;
        if (active_app_requests_ == 0 && owner_ == GpuOwner::App) app_idle_since_ = Clock::now();
    }
    cv_.notify_all();
}

bool ModelScheduler::auto_return_armed_locked() const {
    return !shutdown_ && !co_resident_ && owner_ == GpuOwner::App && coding_waiting_ > 0 && active_app_requests_ == 0 &&
           cfg_.auto_return.count() > 0;
}

bool ModelScheduler::coding_blocked_locked() const { return !shutdown_ && !co_resident_ && owner_ == GpuOwner::App; }

void ModelScheduler::pop_waiter_locked() {
    if (--coding_waiting_ == 0) {
        first_wait_at_ = {};
        waiting_model_.clear();
    }
}

void ModelScheduler::claim_coding_locked(const std::string& model) {
    if (!co_resident_) {
        owner_ = GpuOwner::Coding;
        owner_model_ = model;
    }
}

void ModelScheduler::ensure_watcher_locked() {
    if (watcher_.joinable() || shutdown_ || cfg_.auto_return.count() <= 0) return;
    watcher_ = std::thread([this] { run_watcher(); });
}

void ModelScheduler::run_watcher() {
    std::unique_lock<std::mutex> lock(mu_);
    while (!shutdown_) {
        cv_.wait(lock, [this] { return shutdown_ || auto_return_armed_locked(); });
        if (shutdown_) break;
        const Clock::time_point base = app_idle_since_ == Clock::time_point{} ? Clock::now() : app_idle_since_;
        const Clock::time_point deadline = base + cfg_.auto_return;
        cv_.wait_until(lock, deadline, [this] { return !auto_return_armed_locked(); });
        if (auto_return_armed_locked() && Clock::now() >= deadline) {
            owner_ = GpuOwner::Coding;
            app_idle_since_ = {};
            cv_.notify_all();
        }
    }
}

ModelScheduler::WaitResult ModelScheduler::wait_coding_turn(const std::string& model,
                                                            const std::function<bool()>& keepalive) {
    std::unique_lock<std::mutex> lock(mu_);
    if (!model.empty()) last_coding_model_ = model;
    if (shutdown_) return WaitResult::Shutdown;
    if (!coding_blocked_locked()) {
        claim_coding_locked(model);
        return WaitResult::Acquired;
    }
    if (coding_waiting_ == 0) {
        first_wait_at_ = Clock::now();
        waiting_model_ = model;
    }
    coding_waiting_++;
    ensure_watcher_locked();
    cv_.notify_all();
    const auto interval = std::max(std::chrono::milliseconds(10), cfg_.keepalive_interval);
    while (coding_blocked_locked()) {
        if (cv_.wait_for(lock, interval, [this] { return !coding_blocked_locked(); })) break;
        if (!keepalive) continue;
        lock.unlock();
        const bool alive = keepalive();
        lock.lock();
        if (!alive) {
            pop_waiter_locked();
            return WaitResult::Cancelled;
        }
    }
    pop_waiter_locked();
    if (shutdown_) return WaitResult::Shutdown;
    claim_coding_locked(model);
    return WaitResult::Acquired;
}

int ModelScheduler::yield_to_coding() {
    int waiting = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        waiting = coding_waiting_;
        owner_ = GpuOwner::Coding;
        owner_model_ = last_coding_model_;
        app_idle_since_ = {};
    }
    cv_.notify_all();
    return waiting;
}

SchedulerSnapshot ModelScheduler::snapshot(bool coding_active) const {
    std::lock_guard<std::mutex> lock(mu_);
    SchedulerSnapshot snap;
    snap.co_resident = co_resident_;
    snap.owner = owner_;
    snap.owner_model = owner_model_;
    snap.coding_active = coding_active;
    snap.coding_waiting = coding_waiting_;
    if (coding_waiting_ > 0 && first_wait_at_ != Clock::time_point{}) {
        snap.waiting_since_s = std::chrono::duration<double>(Clock::now() - first_wait_at_).count();
        snap.waiting_model = waiting_model_;
    }
    snap.auto_return_s = cfg_.auto_return.count() / 1000;
    return snap;
}

void ModelScheduler::shutdown() {
    std::thread w;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (shutdown_) return;
        shutdown_ = true;
        w = std::move(watcher_);
    }
    cv_.notify_all();
    if (w.joinable()) w.join();
}

nlohmann::json scheduler_json(const SchedulerSnapshot& snap) {
    nlohmann::json out = {{"co_resident", snap.co_resident},         {"owner", gpu_owner_name(snap.owner)},
                          {"coding_active", snap.coding_active},     {"coding_waiting", snap.coding_waiting},
                          {"waiting_since_s", snap.waiting_since_s}, {"auto_return_s", snap.auto_return_s}};
    if (!snap.owner_model.empty()) out["owner_model"] = snap.owner_model;
    if (!snap.waiting_model.empty()) out["waiting_model"] = snap.waiting_model;
    return out;
}

}  // namespace tona::server
