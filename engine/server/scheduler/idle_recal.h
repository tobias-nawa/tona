// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Idle recalibration framework for drifting, schedule-only server parameters (#181,
// research/90-adaptive-parameters-audit.md): probes only when completely idle after a grace period, aborts
// immediately on any incoming request or desktop activity, applies multi-round hysteresis, switches strictly between
// requests, persists under per-(model, device, build) cache keys, and stays frozen under TONA_DETERMINISTIC=1.
#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace tona::backend {
class Backend;
}

namespace tona::server {

class Generator;

enum class StepOutcome { More, Ready, Aborted, Failed };

struct RecalStepResult {
    StepOutcome outcome = StepOutcome::Failed;
    double rel_delta = 0.0;  // max relative change against currently active schedule parameters
    std::string detail;
};

// One schedule-only parameter group registered with IdleRecalibrator (never numerics-affecting parameters).
struct RecalTarget {
    std::string name;
    // Returns true when this target wants recalibration (drift detected or calibration age exceeded).
    std::function<bool(double now_s, double last_commit_s, double interval_s)> needs_recal;
    // Executes one bounded probe step (<= max_probe_ms), checking abort_fn() before any work.
    std::function<RecalStepResult(const std::function<bool()>& abort_fn)> probe_step;
    // Atomically commits the staged candidate (persisting to per-(model, device, build) cache) and returns a summary.
    std::function<std::string()> commit_staged;
    // Drops any partially staged probe state on abort, failure, or hysteresis skip.
    std::function<void()> discard_staged;
};

struct IdleRecalConfig {
    double idle_grace_s = 30.0;        // continuous idle duration before probing starts
    double recal_interval_s = 1800.0;  // periodic recalibration interval (s)
    double cooldown_s = 60.0;          // minimum wait between consecutive recalibration rounds of one target
    double hysteresis_margin = 0.08;   // minimum relative delta (8%) to count as a meaningful shift
    double drift_threshold = 0.15;     // online relative error triggering early recalibration
    double max_probe_ms = 100.0;       // safety cap per probe step (ms)
    int consecutive_rounds = 2;        // consecutive idle rounds exceeding hysteresis before committing
    bool enabled = true;
    bool deterministic = false;

    static IdleRecalConfig from_env(bool deterministic);
};

struct RecalEvent {
    double at_s = 0.0;
    double delta = 0.0;
    std::string target;
    std::string action;  // start, confirm, commit, skip, abort, fail
    std::string detail;
};

struct RecalStats {
    uint64_t starts = 0;
    uint64_t commits = 0;
    uint64_t skipped_hysteresis = 0;
    uint64_t pending_confirms = 0;
    uint64_t aborts_request = 0;
    uint64_t aborts_desktop = 0;
    uint64_t failures = 0;
};

// Coordinates idle recalibration of schedule-only targets on the engine thread.
class IdleRecalibrator {
public:
    explicit IdleRecalibrator(IdleRecalConfig cfg = {});

    // Thread-safe: queued under a lock and taken over by the engine thread at the start of its next tick, so that no
    // other thread touches the target list that the engine thread walks.
    void register_target(RecalTarget target);
    void set_desktop_busy_fn(std::function<bool()> fn);
    void set_log_stderr(bool on) { log_stderr_.store(on, std::memory_order_relaxed); }

    // Thread-safe: called from HTTP threads on request arrival or shutdown to abort any active probe immediately.
    void notify_request_arrival();
    // Engine-thread: marks the server busy (active/queued/parked work), aborting any active probe cleanly.
    void on_busy(double now_s);
    // Explicitly request recalibration of all targets (or one named target) on the next idle window. Thread-safe like
    // register_target: applied at the start of the next tick, after the targets registered before it.
    void request_recalibration(const std::string& target_name = {});

    // Engine-thread idle tick. Returns true while a multi-step probe is in progress and wants another tick soon.
    bool tick(double now_s, bool engine_idle);

    bool enabled() const { return cfg_.enabled && !cfg_.deterministic; }
    bool deterministic() const { return cfg_.deterministic; }
    bool probing() const { return active_idx_.load(std::memory_order_relaxed) >= 0; }
    const IdleRecalConfig& config() const { return cfg_; }
    RecalStats stats() const;
    std::vector<RecalEvent> recent_events() const;

private:
    struct Entry {
        RecalTarget target;
        double last_commit_s = -1.0;
        double next_eligible_s = 0.0;
        int consecutive_hits = 0;
        bool explicit_req = false;
    };

    bool desktop_busy() const;
    void take_over_commands();
    int pick_due_target(double now_s) const;
    void abort_active(double now_s, bool desktop);
    bool finish_step(Entry& e, double now_s, const RecalStepResult& res);
    void handle_ready(Entry& e, double now_s, double rel_delta);
    void record_event(double now_s, const std::string& target, const std::string& action, double delta,
                      const std::string& detail);

    IdleRecalConfig cfg_;
    std::vector<Entry> targets_;  // engine thread only
    std::mutex cmd_mu_;           // the commands of other threads, applied by take_over_commands()
    std::vector<Entry> new_targets_;
    std::vector<std::string> requests_;  // names; empty: every target
    std::function<bool()> desktop_busy_fn_;
    mutable std::mutex ev_mu_;
    std::deque<RecalEvent> events_;
    RecalStats stats_;
    std::atomic<bool> req_abort_{false};
    double idle_since_s_ = 0.0;
    std::atomic<int> active_idx_{-1};
    bool idle_active_ = false;
    std::atomic<bool> log_stderr_{true};
};

// Built-in schedule-only target: width-sweep pass-cost recalibration using PassCostModel (#174) hooks.
RecalTarget make_pass_cost_recal_target(Generator& gen, double drift_threshold, double max_probe_ms,
                                        std::function<double()> clock_ms = {});

// Read-only desktop-activity probe checking backend VRAM reserve expansion / headroom pressure.
std::function<bool()> make_desktop_busy_probe(const backend::Backend& be);

}  // namespace tona::server
