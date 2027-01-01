// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/scheduler/idle_recal.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <format>
#include <memory>
#include <vector>

#include "base/env.h"
#include "core/backend.h"
#include "server/engine.h"
#include "server/generator.h"
#include "server/routes/http_util.h"
#include "server/scheduler/pass_cost_model.h"

namespace tona::server {

namespace {

using Clock = std::chrono::steady_clock;

constexpr size_t kMaxEventLog = 32;
constexpr std::array<int, 3> kProbeWidths = {1, 2, 4};
constexpr int kProbeReps = 3;

double steady_s() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

double steady_ms() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }

double median3(std::array<double, kProbeReps> v) {
    std::sort(v.begin(), v.end());
    return v[1];
}

int find_empty_slot(backend::Backend& be) {
    const int saved = be.slot();
    int found = -1;
    for (int s = 0; s < be.seqs(); ++s) {
        if (!be.slot_active(s)) continue;
        be.use_slot(s);
        if (be.tokens().empty() && !be.has_state()) {
            found = s;
            break;
        }
    }
    if (saved >= 0 && be.slot() != saved) be.use_slot(saved);
    return found;
}

void fit_base_and_slope(const std::array<double, 3>& meds, double& base_ms, double& width_ms) {
    // Ordinary least squares over x = w - 1 in {0, 1, 3}.
    constexpr std::array<double, 3> xs = {0.0, 1.0, 3.0};
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (size_t i = 0; i < 3; ++i) {
        sx += xs[i], sy += meds[i], sxx += xs[i] * xs[i], sxy += xs[i] * meds[i];
    }
    const double den = 3.0 * sxx - sx * sx;
    const double slope = den > 0.0 ? (3.0 * sxy - sx * sy) / den : 0.0;
    width_ms = std::clamp(slope, 0.0, PassCostModel::kMaxSlopeMs);
    base_ms = std::clamp((sy - width_ms * sx) / 3.0, PassCostModel::kMinBaseMs, PassCostModel::kMaxBaseMs);
}

double max_width_rel_delta(const PassCostModel& cur, double new_base, double new_width) {
    double best = 0.0;
    for (int w = 1; w <= backend::BMAX; ++w) {
        const double old_ms = cur.predict_mtp(w, 0);
        const double cand_ms = new_base + new_width * static_cast<double>(w - 1);
        const double rel = std::fabs(cand_ms - old_ms) / std::max(old_ms, 1.0);
        best = std::max(best, rel);
    }
    return best;
}

struct PassCostProbeState {
    Generator& gen;
    double drift_threshold;
    double max_probe_ms;
    std::function<double()> clock_ms;
    std::array<std::array<double, kProbeReps>, 3> samples{};
    PassCostFit staged{};
    int scratch_slot = -1;
    int saved_slot = -1;
    int step_idx = 0;
    bool has_staged = false;

    double now_ms() const { return clock_ms ? clock_ms() : steady_ms(); }

    void recover_after_error() noexcept {
        backend::Backend& be = gen.backend();
        if (scratch_slot >= 0) {
            try {
                be.use_slot(scratch_slot);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "idle_recal: select scratch slot %d failed: %s\n", scratch_slot, e.what());
            }
        }
        gen.slot_rewinds(-1);
        try {
            be.recover();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "idle_recal: backend recover failed: %s\n", e.what());
        }
        if (saved_slot >= 0) {
            try {
                be.use_slot(saved_slot);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "idle_recal: restore slot %d failed: %s\n", saved_slot, e.what());
            }
        }
        scratch_slot = -1;
        saved_slot = -1;
        step_idx = 0;
        has_staged = false;
    }

    void cleanup_slot() {
        if (scratch_slot < 0) return;
        backend::Backend& be = gen.backend();
        try {
            be.use_slot(scratch_slot);
            be.reset();
            if (saved_slot >= 0) be.use_slot(saved_slot);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "idle_recal: slot cleanup failed: %s\n", e.what());
            recover_after_error();
            return;
        }
        scratch_slot = -1;
        saved_slot = -1;
    }

    void clear() {
        cleanup_slot();
        step_idx = 0;
        has_staged = false;
    }

    bool run_probe_pass(double& took, std::string& err) {
        backend::Backend& be = gen.backend();
        try {
            if (step_idx == 0) {
                saved_slot = be.slot();
                scratch_slot = find_empty_slot(be);
                if (scratch_slot < 0) {
                    saved_slot = -1;
                    err = "no empty slot";
                    return false;
                }
            }
            const int wi = step_idx / kProbeReps;
            const int w = kProbeWidths[static_cast<size_t>(wi)];
            const std::array<int32_t, 4> toks = {1, 2, 3, 4};

            be.use_slot(scratch_slot);
            be.reset();
            const double t0 = now_ms();
            be.forward(toks.data(), w);
            took = now_ms() - t0;
            be.reset();
            if (saved_slot >= 0) be.use_slot(saved_slot);
            return true;
        } catch (const std::exception& e) {
            recover_after_error();
            err = std::format("probe exception: {}", e.what());
            return false;
        }
    }

    RecalStepResult step(const std::function<bool()>& abort_fn) {
        if (abort_fn && abort_fn()) {
            clear();
            return {StepOutcome::Aborted, 0.0, "aborted before step"};
        }
        double took = 0.0;
        std::string err;
        if (!run_probe_pass(took, err)) return {StepOutcome::Failed, 0.0, err};

        if (abort_fn && abort_fn()) {
            clear();
            return {StepOutcome::Aborted, 0.0, "aborted after step"};
        }
        if (!std::isfinite(took) || took < PassCostModel::kMinSampleMs || took > max_probe_ms) {
            clear();
            return {StepOutcome::Failed, 0.0, std::format("probe {:.2f} ms out of bounds", took)};
        }
        const int wi = step_idx / kProbeReps;
        const int ri = step_idx % kProbeReps;
        samples[static_cast<size_t>(wi)][static_cast<size_t>(ri)] = took;
        ++step_idx;
        if (step_idx < static_cast<int>(kProbeWidths.size()) * kProbeReps) return {StepOutcome::More, 0.0, ""};

        const std::array<double, 3> meds = {median3(samples[0]), median3(samples[1]), median3(samples[2])};
        staged = gen.pass_cost_model().fit();
        fit_base_and_slope(meds, staged.base_ms, staged.width_ms);
        staged.samples = std::max<uint64_t>(staged.samples, PassCostModel::kCalibratedSamples);
        const double delta = max_width_rel_delta(gen.pass_cost_model(), staged.base_ms, staged.width_ms);
        cleanup_slot();
        step_idx = 0;
        has_staged = true;
        return {StepOutcome::Ready, delta, ""};
    }

    std::string commit() {
        if (!has_staged) return "nothing staged";
        const PassCostFit old_fit = gen.pass_cost_model().fit();
        const PassCostFit cand = staged;
        has_staged = false;
        gen.apply_pass_cost_calibration(cand, true);
        const PassCostCacheKey& key = gen.pass_cost_model().cache_key();
        return std::format("base {:.2f}->{:.2f} ms, width {:.2f}->{:.2f} ms/tok (key={:016x}/{}/{})", old_fit.base_ms,
                           cand.base_ms, old_fit.width_ms, cand.width_ms, key.model_fp, key.device, key.build_id);
    }
};

}  // namespace

IdleRecalConfig IdleRecalConfig::from_env(bool deterministic) {
    IdleRecalConfig cfg;
    cfg.deterministic = deterministic;
    cfg.enabled = !deterministic && tona::env::integer("TONA_IDLE_RECAL", 1) != 0;
    cfg.idle_grace_s = std::max(0.0, tona::env::number("TONA_IDLE_RECAL_GRACE_S", cfg.idle_grace_s));
    cfg.recal_interval_s = std::max(1.0, tona::env::number("TONA_IDLE_RECAL_INTERVAL_S", cfg.recal_interval_s));
    cfg.cooldown_s = std::max(0.0, tona::env::number("TONA_IDLE_RECAL_COOLDOWN_S", cfg.cooldown_s));
    cfg.hysteresis_margin =
        std::clamp(tona::env::number("TONA_IDLE_RECAL_HYSTERESIS", cfg.hysteresis_margin), 0.0, 1.0);
    cfg.consecutive_rounds =
        std::max(1, static_cast<int>(tona::env::integer("TONA_IDLE_RECAL_ROUNDS", cfg.consecutive_rounds)));
    return cfg;
}

IdleRecalibrator::IdleRecalibrator(IdleRecalConfig cfg) : cfg_(cfg) {}

void IdleRecalibrator::register_target(RecalTarget target) {
    Entry e;
    e.target = std::move(target);
    std::lock_guard lk(cmd_mu_);
    new_targets_.push_back(std::move(e));
}

void IdleRecalibrator::set_desktop_busy_fn(std::function<bool()> fn) { desktop_busy_fn_ = std::move(fn); }

void IdleRecalibrator::notify_request_arrival() { req_abort_.store(true, std::memory_order_release); }

void IdleRecalibrator::on_busy(double now_s) {
    if (active_idx_ >= 0) abort_active(now_s, false);
    idle_active_ = false;
    req_abort_.store(false, std::memory_order_release);
}

void IdleRecalibrator::request_recalibration(const std::string& target_name) {
    if (!enabled()) return;
    std::lock_guard lk(cmd_mu_);
    requests_.push_back(target_name);
}

// The engine thread takes over what other threads queued: new targets first, then the requests for them
void IdleRecalibrator::take_over_commands() {
    std::lock_guard lk(cmd_mu_);
    for (Entry& e : new_targets_) targets_.push_back(std::move(e));
    new_targets_.clear();
    for (const std::string& name : requests_)
        for (Entry& e : targets_)
            if (name.empty() || e.target.name == name) e.explicit_req = true, e.next_eligible_s = 0.0;
    requests_.clear();
}

bool IdleRecalibrator::desktop_busy() const { return desktop_busy_fn_ && desktop_busy_fn_(); }

int IdleRecalibrator::pick_due_target(double now_s) const {
    for (size_t i = 0; i < targets_.size(); ++i) {
        const Entry& e = targets_[i];
        if (now_s < e.next_eligible_s) continue;
        if (e.explicit_req ||
            (e.target.needs_recal && e.target.needs_recal(now_s, e.last_commit_s, cfg_.recal_interval_s)))
            return static_cast<int>(i);
    }
    return -1;
}

void IdleRecalibrator::abort_active(double now_s, bool desktop) {
    if (active_idx_ < 0 || active_idx_ >= static_cast<int>(targets_.size())) {
        active_idx_ = -1;
        return;
    }
    Entry& e = targets_[static_cast<size_t>(active_idx_)];
    if (e.target.discard_staged) e.target.discard_staged();
    {
        std::lock_guard lk(ev_mu_);
        if (desktop)
            ++stats_.aborts_desktop;
        else
            ++stats_.aborts_request;
    }
    record_event(now_s, e.target.name, "abort", 0.0, desktop ? "desktop activity" : "request arrival");
    active_idx_ = -1;
}

void IdleRecalibrator::handle_ready(Entry& e, double now_s, double rel_delta) {
    if (!std::isfinite(rel_delta) || rel_delta < cfg_.hysteresis_margin) {
        e.consecutive_hits = 0;
        e.explicit_req = false;
        e.next_eligible_s = now_s + cfg_.cooldown_s;
        if (e.target.discard_staged) e.target.discard_staged();
        {
            std::lock_guard lk(ev_mu_);
            ++stats_.skipped_hysteresis;
        }
        record_event(now_s, e.target.name, "skip", rel_delta, "within hysteresis band");
        return;
    }
    ++e.consecutive_hits;
    if (e.consecutive_hits < cfg_.consecutive_rounds) {
        e.next_eligible_s = now_s + cfg_.cooldown_s;
        if (e.target.discard_staged) e.target.discard_staged();
        {
            std::lock_guard lk(ev_mu_);
            ++stats_.pending_confirms;
        }
        record_event(now_s, e.target.name, "confirm", rel_delta,
                     std::format("round {}/{}", e.consecutive_hits, cfg_.consecutive_rounds));
        return;
    }
    if (req_abort_.load(std::memory_order_acquire) || desktop_busy()) {
        abort_active(now_s, desktop_busy());
        return;
    }
    const std::string detail = e.target.commit_staged ? e.target.commit_staged() : "";
    e.consecutive_hits = 0;
    e.explicit_req = false;
    e.last_commit_s = now_s;
    e.next_eligible_s = now_s + cfg_.cooldown_s;
    {
        std::lock_guard lk(ev_mu_);
        ++stats_.commits;
    }
    record_event(now_s, e.target.name, "commit", rel_delta, detail);
}

void IdleRecalibrator::record_event(double now_s, const std::string& target, const std::string& action, double delta,
                                    const std::string& detail) {
    if (log_stderr_.load(std::memory_order_relaxed)) {
        std::fprintf(stderr, "idle_recal: target=%s action=%s delta=%.1f%% %s\n", target.c_str(), action.c_str(),
                     delta * 100.0, detail.c_str());
    }
    std::lock_guard lk(ev_mu_);
    if (events_.size() >= kMaxEventLog) events_.pop_front();
    events_.push_back({now_s, delta, target, action, detail});
}

bool IdleRecalibrator::finish_step(Entry& e, double now_s, const RecalStepResult& res) {
    if (res.outcome == StepOutcome::More) return true;
    if (res.outcome == StepOutcome::Aborted) {
        abort_active(now_s, desktop_busy() && !req_abort_.load(std::memory_order_acquire));
        idle_active_ = false;
        return false;
    }
    if (res.outcome == StepOutcome::Failed) {
        if (e.target.discard_staged) e.target.discard_staged();
        e.explicit_req = false;
        e.next_eligible_s = now_s + cfg_.cooldown_s;
        {
            std::lock_guard lk(ev_mu_);
            ++stats_.failures;
        }
        record_event(now_s, e.target.name, "fail", 0.0, res.detail);
        active_idx_ = -1;
        return false;
    }
    handle_ready(e, now_s, res.rel_delta);
    active_idx_ = -1;
    return false;
}

bool IdleRecalibrator::tick(double now_s, bool engine_idle) {
    if (!enabled()) return false;
    take_over_commands();
    if (targets_.empty()) return false;
    const bool req_arrived = req_abort_.load(std::memory_order_acquire);
    const bool desk = desktop_busy();
    if (!engine_idle || req_arrived || desk) {
        if (active_idx_ >= 0) abort_active(now_s, desk && !req_arrived);
        idle_active_ = false;
        if (!engine_idle) req_abort_.store(false, std::memory_order_release);
        return false;
    }
    if (!idle_active_) {
        idle_since_s_ = now_s;
        idle_active_ = true;
    }
    if (now_s - idle_since_s_ < cfg_.idle_grace_s) return false;

    if (active_idx_ < 0) {
        active_idx_ = pick_due_target(now_s);
        if (active_idx_ < 0) return false;
        {
            std::lock_guard lk(ev_mu_);
            ++stats_.starts;
        }
        record_event(now_s, targets_[static_cast<size_t>(active_idx_)].target.name, "start", 0.0, "idle probe");
    }

    Entry& e = targets_[static_cast<size_t>(active_idx_)];
    const auto abort_check = [this] { return req_abort_.load(std::memory_order_acquire) || desktop_busy(); };
    return finish_step(e, now_s, e.target.probe_step(abort_check));
}

RecalStats IdleRecalibrator::stats() const {
    std::lock_guard lk(ev_mu_);
    return stats_;
}

std::vector<RecalEvent> IdleRecalibrator::recent_events() const {
    std::lock_guard lk(ev_mu_);
    return {events_.begin(), events_.end()};
}

RecalTarget make_pass_cost_recal_target(Generator& gen, double drift_threshold, double max_probe_ms,
                                        std::function<double()> clock_ms) {
    auto state = std::make_shared<PassCostProbeState>(
        PassCostProbeState{gen, drift_threshold, max_probe_ms, std::move(clock_ms)});
    RecalTarget t;
    t.name = "pass_cost";
    t.needs_recal = [state](double now_s, double last_commit_s, double interval_s) {
        const PassCostModel& m = state->gen.pass_cost_model();
        if (m.deterministic()) return false;
        const bool drifted = m.fit().samples >= 16 && m.recent_rel_error() >= state->drift_threshold;
        const bool aged = last_commit_s >= 0.0 ? (now_s - last_commit_s >= interval_s) : (now_s >= interval_s);
        return drifted || aged;
    };
    t.probe_step = [state](const std::function<bool()>& abort_fn) { return state->step(abort_fn); };
    t.commit_staged = [state] { return state->commit(); };
    t.discard_staged = [state] { state->clear(); };
    return t;
}

std::function<bool()> make_desktop_busy_probe(const backend::Backend& be) {
    const size_t base_reserve = be.kv_pool_stats().vram_effective_reserve_bytes;
    return [&be, base_reserve] {
        const backend::KvPoolStats st = be.kv_pool_stats();
        if (base_reserve > 0 && st.vram_effective_reserve_bytes > base_reserve) return true;
        return st.vram_reserve_floor_bytes > 0 && st.headroom_bytes < st.vram_reserve_floor_bytes;
    };
}

void Engine::init_idle_recal() {
    recal_ = std::make_unique<IdleRecalibrator>(IdleRecalConfig::from_env(backend::deterministic()));
    recal_->set_desktop_busy_fn(make_desktop_busy_probe(gen_.backend()));
    recal_->register_target(
        make_pass_cost_recal_target(gen_, recal_->config().drift_threshold, recal_->config().max_probe_ms));
}

bool Engine::recal_active() const { return recal_ && recal_->enabled(); }

void Engine::run_idle_housekeeping() {
    if (card_loaned_) return;  // the passes of both would meet the loan of the page reader
    if (poll_idle_) {
        try {
            poll_idle_ = gen_.idle_tick();
            gen_.park_idle_if_requested({});
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s Idle VRAM housekeeping failed: %s\n", hms().c_str(), e.what());
        }
    }
    if (recal_) {
        try {
            recal_->tick(steady_s(), true);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s Idle recalibration failed: %s\n", hms().c_str(), e.what());
        }
    }
}

void Engine::mark_recal_busy() {
    if (recal_) recal_->on_busy(steady_s());
}

}  // namespace tona::server
