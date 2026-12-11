// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Backend-neutral pass-cost estimator: models verify-pass latency t(width, slots, depth) and drafter step costs using
// optional backend PassCosts as a cold-start prior, online bounded RLS refinement from measured timings, and atomic
// per-(model, device, build) disk caching. Frozen in deterministic mode (TONA_DETERMINISTIC=1).
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>

#include "core/backend_types.h"

namespace tona::server {

enum class PassKind { Mtp, Multi, DFlash };

struct PassCostCacheKey {
    uint64_t model_fp = 0;
    std::string device;
    std::string build_id;

    bool valid() const { return model_fp != 0 && !device.empty() && !build_id.empty(); }
};

struct PassCostFit {
    double base_ms = 0;      // fixed pass latency (ms)
    double width_ms = 0;     // per extra token in the verify pass (ms / token)
    double slot_ms = 0;      // per extra concurrent slot in a shared pass (ms / slot)
    double depth_ms = 0;     // per token per 1,000 KV positions (ms / (token * 1K pos))
    double mtp_step_ms = 0;  // chained MTP step (ms)
    double mtp_fill_ms = 0;  // MTP catch-up fill (ms)
    double dflash_ms = 0;    // DFlash block draft (ms)
    uint64_t samples = 0;    // accepted forward-pass observations
    uint64_t outliers = 0;   // rejected outlier observations
    double blend = 0;        // weight of the online fit in [0, 1]
};

// Default build identifier mixed into the disk cache key so binary changes invalidate stale fits.
std::string default_pass_cost_build_id();

// Default user cache directory for persisted pass-cost fits (empty when disabled via TONA_COSTS_CACHE=0).
std::filesystem::path default_pass_cost_cache_dir();

// Online pass-cost model t(width, slots, depth) with cold-start prior, bounded RLS updates, and disk persistence.
// Predicts:
//   t_fit(w, s, d) = base_ms + width_ms * (w - 1) + slot_ms * (s - 1) + depth_ms * w * (d / 1000.0)
// Non-negative slopes guarantee monotonicity in width, slot count, and context depth.
class PassCostModel {
public:
    static constexpr double kMinSampleMs = 0.05;     // filters mock backends and timer floor noise
    static constexpr double kMaxSampleMs = 10000.0;  // 10 s upper guard against stalls
    static constexpr double kMaxDrafterMs = 1000.0;  // 1 s upper guard for drafter steps
    static constexpr double kMinBaseMs = 0.05;
    static constexpr double kMaxBaseMs = 5000.0;
    static constexpr double kMaxSlopeMs = 2000.0;
    static constexpr double kMaxDepthMsPer1K = 500.0;
    static constexpr double kOutlierRatio = 4.0;
    static constexpr uint64_t kMinOutlierSamples = 8;
    static constexpr uint64_t kMinBlendSamples = 4;
    static constexpr uint64_t kSaveInterval = 64;
    static constexpr uint64_t kCalibratedSamples = 128;

    PassCostModel();

    // Initialize from an optional backend prior (nullptr uses generic fallback and fast self-calibration).
    void configure(const backend::PassCosts* prior, bool deterministic);

    // Explicit env overrides pin a drafter cost so online updates do not overwrite user-configured values.
    void pin_mtp_step(double ms);
    void pin_mtp_fill(double ms);
    void pin_dflash_draft(double ms);

    void set_deterministic(bool deterministic) { deterministic_ = deterministic; }
    bool deterministic() const { return deterministic_; }
    void set_observing(bool observing) { observing_ = observing; }
    bool observing() const { return observing_; }
    bool has_backend_prior() const { return has_backend_prior_; }
    bool dirty() const { return dirty_; }
    double recent_rel_error() const { return recent_rel_err_; }
    const PassCostCacheKey& cache_key() const { return cache_key_; }

    // Predict pass latency (ms) for width in [1, BMAX], slots >= 1, depth >= 0.
    double predict(int width, int slots, int64_t depth, PassKind kind = PassKind::Mtp) const;
    double predict_mtp(int width, int64_t depth) const { return predict(width, 1, depth, PassKind::Mtp); }
    double predict_multi(int width, int slots, int64_t depth) const {
        return predict(width, slots > 1 ? slots : 2, depth, PassKind::Multi);
    }
    double predict_dflash(int width, int64_t depth) const { return predict(width, 1, depth, PassKind::DFlash); }

    double mtp_step_ms() const { return deterministic_ ? prior_step_ms_ : step_ms_; }
    double mtp_fill_ms() const { return deterministic_ ? prior_fill_ms_ : fill_ms_; }
    double dflash_draft_ms() const { return deterministic_ ? prior_dflash_ms_ : dflash_ms_; }

    // Record real timings from Generator. Ignored when deterministic or outside validity / outlier bounds.
    bool observe_pass(int width, int slots, int64_t depth, double ms);
    bool observe_mtp_step(double ms);
    bool observe_mtp_fill(double ms);
    bool observe_dflash(double ms);

    // Idle recalibration hooks (#181): reset covariance for a fresh sweep, or apply an external fit directly.
    void reset_for_recalibration(bool keep_current = true);
    bool apply_calibration(const PassCostFit& cal, bool persist = true);
    PassCostFit fit() const;

    // Disk persistence keyed by (model_fp, device, build_id).
    void bind_cache(PassCostCacheKey key, std::filesystem::path dir = {});
    bool load_cache();
    bool save_cache();
    void maybe_save_cache();
    void save_cache_if_dirty();
    std::filesystem::path cache_file_path() const;

private:
    static constexpr int kDim = 4;
    static constexpr double kDepthScale = 10000.0;  // internal scaling (10K tokens) for matrix conditioning
    static constexpr double kProcessLeak = 0.005;   // bounded-covariance leakage toward p0_ (prevents windup)
    static constexpr double kDrafterEma = 0.15;

    double eval_fit(int width, int slots, int64_t depth) const;
    double prior_table_ms(PassKind kind, int width) const;
    double blend_weight() const;
    void init_prior_theta();
    void reset_covariance(double scale = 1.0);
    void rls_update(const std::array<double, kDim>& phi, double ms);
    bool update_drafter(double& cur, uint64_t& count, bool pinned, double ms);

    std::array<double, backend::BMAX + 1> prior_mtp_{};
    std::array<double, backend::BMAX + 1> prior_multi_{};
    std::array<double, backend::BMAX + 1> prior_dflash_{};
    std::array<double, kDim> theta_{};
    std::array<double, kDim> prior_theta_{};
    std::array<double, kDim> p0_{};
    std::array<std::array<double, kDim>, kDim> cov_{};

    double prior_step_ms_ = 1.15;
    double prior_fill_ms_ = 1.3;
    double prior_dflash_ms_ = 6.3;
    double step_ms_ = 1.15;
    double fill_ms_ = 1.3;
    double dflash_ms_ = 6.3;
    double recent_rel_err_ = 0.0;

    uint64_t samples_ = 0;
    uint64_t outliers_ = 0;
    uint64_t step_samples_ = 0;
    uint64_t fill_samples_ = 0;
    uint64_t dflash_samples_ = 0;
    uint64_t since_save_ = 0;

    PassCostCacheKey cache_key_;
    std::filesystem::path cache_dir_;

    bool has_backend_prior_ = false;
    bool deterministic_ = false;
    bool observing_ = true;
    bool dirty_ = false;
    bool pin_step_ = false;
    bool pin_fill_ = false;
    bool pin_dflash_ = false;
};

}  // namespace tona::server
