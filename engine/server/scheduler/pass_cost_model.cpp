// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/scheduler/pass_cost_model.h"

#ifdef _WIN32
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <format>
#include <fstream>
#include <sstream>

#include "base/env.h"

namespace tona::server {

namespace {

// v2 invalidates v1 caches that recorded cold-clock post-load warm-up samples into width_ms (#89).
constexpr const char* kCacheTag = "tona-pass-cost-v2";

// Reference cold-start tables measured on hip-gfx1200 (research/measurements/2026-10-23-verify-pass.md,
// 2026-10-25-width-8.md, 2026-10-26-parallel.md, 2026-11-12-verify-pass.md).
constexpr std::array<double, backend::BMAX + 1> kDefaultMtp = {0, 23.7, 28.9, 32.5, 35.9, 41.7, 46.1, 49.6, 52.6};
constexpr std::array<double, backend::BMAX + 1> kDefaultMulti = {0, 24.2, 33.0, 37.1, 41.7, 48.9, 54.0, 58.4, 63.0};
constexpr std::array<double, backend::BMAX + 1> kDefaultDFlash = {0, 22.9, 31.3, 37.0, 41.7, 50.6, 57.3, 62.6, 67.6};

constexpr double kDefaultMtpStepMs = 1.15;
constexpr double kDefaultMtpFillMs = 1.3;
constexpr double kDefaultDFlashMs = 6.3;

uint64_t fnv1a_bytes(uint64_t h, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

uint64_t hash_cache_key(const PassCostCacheKey& key) {
    uint64_t h = 14695981039346656037ull;
    h = fnv1a_bytes(h, &key.model_fp, sizeof(key.model_fp));
    const char sep = '\0';
    h = fnv1a_bytes(h, &sep, 1);
    h = fnv1a_bytes(h, key.device.data(), key.device.size());
    h = fnv1a_bytes(h, &sep, 1);
    h = fnv1a_bytes(h, key.build_id.data(), key.build_id.size());
    return h;
}

void sanitize_table(std::array<double, backend::BMAX + 1>& dst, const double* src,
                    const std::array<double, backend::BMAX + 1>& fallback) {
    dst[0] = 0.0;
    const bool use_src = src != nullptr && std::isfinite(src[1]) && src[1] > 0.0;
    double prev = PassCostModel::kMinBaseMs;
    for (int w = 1; w <= backend::BMAX; ++w) {
        double v = use_src ? src[w] : fallback[static_cast<size_t>(w)];
        if (!std::isfinite(v) || v <= 0.0) v = prev;
        v = std::clamp(v, prev, PassCostModel::kMaxSampleMs);
        dst[static_cast<size_t>(w)] = v;
        prev = v;
    }
}

std::string sanitize_field(const std::string& in) {
    std::string out = in;
    for (char& c : out)
        if (c == '\n' || c == '\r' || c == '\t' || c == ' ') c = '_';
    return out;
}

bool ensure_private_dir(const std::filesystem::path& dir) {
    if (dir.empty()) return false;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return false;
#ifndef _WIN32
    std::filesystem::permissions(dir, std::filesystem::perms::owner_all, std::filesystem::perm_options::replace, ec);
#endif
    return true;
}

bool write_private_file(const std::filesystem::path& path, const std::string& body) {
    const std::string s = path.string();
#ifdef _WIN32
    DeleteFileA(s.c_str());
    HANDLE h = CreateFileA(s.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    DWORD written = 0;
    const BOOL ok = WriteFile(h, body.data(), static_cast<DWORD>(body.size()), &written, nullptr);
    CloseHandle(h);
    return ok && written == static_cast<DWORD>(body.size());
#else
    ::unlink(s.c_str());
    const int fd = ::open(s.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    size_t off = 0;
    bool ok = true;
    while (off < body.size()) {
        const ssize_t n = ::write(fd, body.data() + off, body.size() - off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            ok = false;
            break;
        }
        off += static_cast<size_t>(n);
    }
    if (::close(fd) != 0) ok = false;
    return ok;
#endif
}

bool atomic_replace(const std::filesystem::path& tmp, const std::filesystem::path& dst) {
#ifdef _WIN32
    return MoveFileExA(tmp.string().c_str(), dst.string().c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
    std::error_code ec;
    std::filesystem::rename(tmp, dst, ec);
    return !ec;
#endif
}

uint64_t current_pid() {
#ifdef _WIN32
    return static_cast<uint64_t>(_getpid());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

bool positive_finite(double v) { return std::isfinite(v) && v > 0.0; }

bool has_valid_prior(const backend::PassCosts* prior) {
    if (!prior) return false;
    return positive_finite(prior->pass[1]) || positive_finite(prior->multi[1]) ||
           positive_finite(prior->dflash_pass[1]);
}

double positive_or(double v, double fallback) { return positive_finite(v) ? v : fallback; }

bool valid_pass_sample(int width, int slots, int64_t depth, double ms) {
    if (width < 1 || width > backend::BMAX || slots < 1 || depth < 0) return false;
    return std::isfinite(ms) && ms >= PassCostModel::kMinSampleMs && ms <= PassCostModel::kMaxSampleMs;
}

void apply_drafter_if_valid(double& dst, bool pinned, double val) {
    if (pinned || !std::isfinite(val)) return;
    if (val >= PassCostModel::kMinSampleMs && val <= PassCostModel::kMaxDrafterMs) dst = val;
}

bool valid_fit_numbers(const PassCostFit& cal) {
    if (!std::isfinite(cal.base_ms) || !std::isfinite(cal.width_ms) || !std::isfinite(cal.slot_ms) ||
        !std::isfinite(cal.depth_ms))
        return false;
    if (cal.base_ms < PassCostModel::kMinBaseMs || cal.base_ms > PassCostModel::kMaxBaseMs) return false;
    if (cal.width_ms < 0.0 || cal.width_ms > PassCostModel::kMaxSlopeMs) return false;
    if (cal.slot_ms < 0.0 || cal.slot_ms > PassCostModel::kMaxSlopeMs) return false;
    return cal.depth_ms >= 0.0 && cal.depth_ms <= PassCostModel::kMaxDepthMsPer1K;
}

}  // namespace

std::string default_pass_cost_build_id() {
    if (const char* override_id = tona::env::text("TONA_BUILD_ID")) return sanitize_field(override_id);
#if defined(__clang__)
    const std::string cc = std::format("clang-{}.{}.{}", __clang_major__, __clang_minor__, __clang_patchlevel__);
#elif defined(__GNUC__)
    const std::string cc = std::format("gcc-{}.{}.{}", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
#elif defined(_MSC_VER)
    const std::string cc = std::format("msvc-{}", _MSC_VER);
#else
    const std::string cc = "cc-unknown";
#endif
#if defined(_WIN32)
    const char* os = "win";
#elif defined(__APPLE__)
    const char* os = "macos";
#else
    const char* os = "linux";
#endif
    return std::format("{}-{}-{}", kCacheTag, os, cc);
}

std::filesystem::path default_pass_cost_cache_dir() {
    if (tona::env::integer("TONA_COSTS_CACHE", 1) == 0) return {};
    if (const char* override_dir = tona::env::text("TONA_PASS_COST_CACHE_DIR")) return override_dir;
    if (const char* xdg = tona::env::text("XDG_CACHE_HOME")) return std::filesystem::path(xdg) / "tona" / "pass-costs";
#ifdef _WIN32
    if (const char* local = tona::env::text("LOCALAPPDATA"))
        return std::filesystem::path(local) / "tona" / "pass-costs";
    if (const char* prof = tona::env::text("USERPROFILE"))
        return std::filesystem::path(prof) / ".cache" / "tona" / "pass-costs";
#else
    if (const char* home = tona::env::text("HOME"))
        return std::filesystem::path(home) / ".cache" / "tona" / "pass-costs";
#endif
    return {};
}

PassCostModel::PassCostModel() { configure(nullptr, false); }

void PassCostModel::configure(const backend::PassCosts* prior, bool deterministic) {
    deterministic_ = deterministic;
    has_backend_prior_ = has_valid_prior(prior);
    sanitize_table(prior_mtp_, prior ? prior->pass : nullptr, kDefaultMtp);
    sanitize_table(prior_multi_, prior ? prior->multi : nullptr, kDefaultMulti);
    sanitize_table(prior_dflash_, prior ? prior->dflash_pass : nullptr, kDefaultDFlash);
    prior_step_ms_ = positive_or(prior ? prior->step : 0.0, kDefaultMtpStepMs);
    prior_fill_ms_ = positive_or(prior ? prior->fill : 0.0, kDefaultMtpFillMs);
    prior_dflash_ms_ = positive_or(prior ? prior->dflash_drf : 0.0, kDefaultDFlashMs);
    if (!pin_step_) step_ms_ = prior_step_ms_;
    if (!pin_fill_) fill_ms_ = prior_fill_ms_;
    if (!pin_dflash_) dflash_ms_ = prior_dflash_ms_;
    p0_ = has_backend_prior_ ? std::array<double, kDim>{25.0, 9.0, 9.0, 9.0}
                             : std::array<double, kDim>{400.0, 100.0, 100.0, 100.0};
    init_prior_theta();
    theta_ = prior_theta_;
    reset_covariance();
    samples_ = outliers_ = step_samples_ = fill_samples_ = dflash_samples_ = since_save_ = 0;
    recent_rel_err_ = 0.0;
    dirty_ = false;
}

void PassCostModel::init_prior_theta() {
    // Ordinary least squares line fit over widths 1..BMAX of prior_mtp_, plus slot delta from prior_multi_.
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0, slot_sum = 0.0;
    for (int w = 1; w <= backend::BMAX; ++w) {
        const double x = static_cast<double>(w - 1), y = prior_mtp_[static_cast<size_t>(w)];
        sx += x, sy += y, sxx += x * x, sxy += x * y;
        slot_sum += std::max(0.0, prior_multi_[static_cast<size_t>(w)] - y);
    }
    const double n = static_cast<double>(backend::BMAX), den = n * sxx - sx * sx;
    const double slope = den > 0.0 ? std::clamp((n * sxy - sx * sy) / den, 0.0, kMaxSlopeMs) : 0.0;
    const double base = std::clamp((sy - slope * sx) / n, kMinBaseMs, kMaxBaseMs);
    prior_theta_ = {base, slope, std::clamp(slot_sum / n, 0.0, kMaxSlopeMs), 0.0};
}

void PassCostModel::reset_covariance(double scale) {
    for (int i = 0; i < kDim; ++i)
        for (int j = 0; j < kDim; ++j) cov_[i][j] = (i == j) ? p0_[i] * scale : 0.0;
}

void PassCostModel::pin_mtp_step(double ms) {
    if (std::isfinite(ms) && ms >= kMinSampleMs && ms <= kMaxDrafterMs)
        prior_step_ms_ = step_ms_ = ms, pin_step_ = true;
}

void PassCostModel::pin_mtp_fill(double ms) {
    if (std::isfinite(ms) && ms >= kMinSampleMs && ms <= kMaxDrafterMs)
        prior_fill_ms_ = fill_ms_ = ms, pin_fill_ = true;
}

void PassCostModel::pin_dflash_draft(double ms) {
    if (std::isfinite(ms) && ms >= kMinSampleMs && ms <= kMaxDrafterMs)
        prior_dflash_ms_ = dflash_ms_ = ms, pin_dflash_ = true;
}

double PassCostModel::prior_table_ms(PassKind kind, int width) const {
    const size_t idx = static_cast<size_t>(std::clamp(width, 1, backend::BMAX));
    if (kind == PassKind::Multi) return prior_multi_[idx];
    if (kind == PassKind::DFlash) return prior_dflash_[idx];
    return prior_mtp_[idx];
}

double PassCostModel::eval_fit(int width, int slots, int64_t depth) const {
    const double w = static_cast<double>(std::clamp(width, 1, backend::BMAX));
    const double s = static_cast<double>(std::max(1, slots) - 1);
    const double d = static_cast<double>(std::max<int64_t>(0, depth)) / kDepthScale;
    const double ms = theta_[0] + theta_[1] * (w - 1.0) + theta_[2] * s + theta_[3] * w * d;
    return std::clamp(ms, kMinBaseMs, kMaxSampleMs);
}

double PassCostModel::blend_weight() const {
    if (deterministic_ || samples_ == 0) return 0.0;
    if (!has_backend_prior_) {
        const double n = static_cast<double>(samples_);
        return n / (n + 2.0);
    }
    if (samples_ < kMinBlendSamples) return 0.0;
    const double n = static_cast<double>(samples_ - (kMinBlendSamples - 1));
    return n / (n + 12.0);
}

double PassCostModel::predict(int width, int slots, int64_t depth, PassKind kind) const {
    const int w = std::clamp(width, 1, backend::BMAX);
    const int s = std::max(1, slots);
    const int64_t d = std::max<int64_t>(0, depth);
    const double prior_ms = prior_table_ms(kind, w);
    const double alpha = blend_weight();
    if (alpha <= 0.0) return prior_ms;
    const double fit_ms = eval_fit(w, s, d);
    return (1.0 - alpha) * prior_ms + alpha * fit_ms;
}

void PassCostModel::rls_update(const std::array<double, kDim>& phi, double ms) {
    std::array<double, kDim> q{};
    double phi_p_phi = 0.0;
    double pred_raw = 0.0;
    for (int i = 0; i < kDim; ++i) {
        pred_raw += phi[i] * theta_[i];
        double acc = 0.0;
        for (int j = 0; j < kDim; ++j) acc += cov_[i][j] * phi[j];
        q[i] = acc;
        phi_p_phi += phi[i] * acc;
    }
    const double rel = 0.04 * ms;
    const double noise_var = std::max(0.25, rel * rel);
    const double inv_den = 1.0 / (noise_var + phi_p_phi);
    const double err = ms - pred_raw;
    for (int i = 0; i < kDim; ++i) theta_[i] += q[i] * inv_den * err;
    theta_[0] = std::clamp(theta_[0], kMinBaseMs, kMaxBaseMs);
    theta_[1] = std::clamp(theta_[1], 0.0, kMaxSlopeMs);
    theta_[2] = std::clamp(theta_[2], 0.0, kMaxSlopeMs);
    theta_[3] = std::clamp(theta_[3], 0.0, kMaxDepthMsPer1K * (kDepthScale / 1000.0));

    for (int i = 0; i < kDim; ++i) {
        for (int j = i; j < kDim; ++j) {
            double v = cov_[i][j] - q[i] * q[j] * inv_den;
            v = (1.0 - kProcessLeak) * v + (i == j ? kProcessLeak * p0_[i] : 0.0);
            if (i == j) v = std::clamp(v, 1e-4, p0_[i]);
            cov_[i][j] = cov_[j][i] = v;
        }
    }
}

bool PassCostModel::observe_pass(int width, int slots, int64_t depth, double ms) {
    if (deterministic_ || !observing_ || !valid_pass_sample(width, slots, depth, ms)) return false;
    const double pre_pred = eval_fit(width, slots, depth);
    if (samples_ >= kMinOutlierSamples) {
        if (ms > kOutlierRatio * pre_pred || ms < pre_pred / kOutlierRatio) {
            ++outliers_;
            return false;
        }
        const double rel_err = std::fabs(ms - pre_pred) / std::max(pre_pred, 1.0);
        recent_rel_err_ = (1.0 - kDrafterEma) * recent_rel_err_ + kDrafterEma * rel_err;
    }
    if (!has_backend_prior_ && samples_ == 0) {
        const double w_factor = 1.0 + 0.15 * static_cast<double>(width - 1);
        theta_[0] = std::clamp(ms / w_factor, kMinBaseMs, kMaxBaseMs);
        theta_[1] = std::clamp(0.15 * theta_[0], 0.0, kMaxSlopeMs);
    }
    const std::array<double, kDim> phi = {
        1.0,
        static_cast<double>(width - 1),
        static_cast<double>(slots - 1),
        static_cast<double>(width) * static_cast<double>(depth) / kDepthScale,
    };
    rls_update(phi, ms);
    ++samples_;
    ++since_save_;
    dirty_ = true;
    return true;
}

bool PassCostModel::update_drafter(double& cur, uint64_t& count, bool pinned, double ms) {
    if (deterministic_ || !observing_ || pinned) return false;
    if (!std::isfinite(ms) || ms < kMinSampleMs || ms > kMaxDrafterMs) return false;
    if (count >= kMinOutlierSamples && (ms > kOutlierRatio * cur || ms < cur / kOutlierRatio)) {
        ++outliers_;
        return false;
    }
    cur = (!has_backend_prior_ && count == 0) ? ms : (1.0 - kDrafterEma) * cur + kDrafterEma * ms;
    cur = std::clamp(cur, kMinSampleMs, kMaxDrafterMs);
    ++count;
    dirty_ = true;
    return true;
}

bool PassCostModel::observe_mtp_step(double ms) { return update_drafter(step_ms_, step_samples_, pin_step_, ms); }
bool PassCostModel::observe_mtp_fill(double ms) { return update_drafter(fill_ms_, fill_samples_, pin_fill_, ms); }
bool PassCostModel::observe_dflash(double ms) { return update_drafter(dflash_ms_, dflash_samples_, pin_dflash_, ms); }

void PassCostModel::reset_for_recalibration(bool keep_current) {
    if (deterministic_) return;
    if (!keep_current) {
        theta_ = prior_theta_;
        if (!pin_step_) step_ms_ = prior_step_ms_;
        if (!pin_fill_) fill_ms_ = prior_fill_ms_;
        if (!pin_dflash_) dflash_ms_ = prior_dflash_ms_;
    }
    reset_covariance();
    samples_ = outliers_ = step_samples_ = fill_samples_ = dflash_samples_ = since_save_ = 0;
    recent_rel_err_ = 0.0;
    dirty_ = false;
}

bool PassCostModel::apply_calibration(const PassCostFit& cal, bool persist) {
    if (deterministic_ || !valid_fit_numbers(cal)) return false;
    theta_ = {cal.base_ms, cal.width_ms, cal.slot_ms, cal.depth_ms * (kDepthScale / 1000.0)};
    apply_drafter_if_valid(step_ms_, pin_step_, cal.mtp_step_ms);
    apply_drafter_if_valid(fill_ms_, pin_fill_, cal.mtp_fill_ms);
    apply_drafter_if_valid(dflash_ms_, pin_dflash_, cal.dflash_ms);
    samples_ = std::max(cal.samples, kCalibratedSamples);
    outliers_ = since_save_ = 0;
    recent_rel_err_ = 0.0;
    reset_covariance(0.1);
    dirty_ = true;
    if (persist) save_cache();
    return true;
}

PassCostFit PassCostModel::fit() const {
    return {theta_[0],     theta_[1],     theta_[2],         theta_[3] / (kDepthScale / 1000.0),
            mtp_step_ms(), mtp_fill_ms(), dflash_draft_ms(), samples_,
            outliers_,     blend_weight()};
}

void PassCostModel::bind_cache(PassCostCacheKey key, std::filesystem::path dir) {
    key.device = sanitize_field(key.device);
    key.build_id = sanitize_field(key.build_id);
    cache_key_ = std::move(key);
    cache_dir_ = dir.empty() ? default_pass_cost_cache_dir() : std::move(dir);
}

std::filesystem::path PassCostModel::cache_file_path() const {
    if (!cache_key_.valid() || cache_dir_.empty()) return {};
    return cache_dir_ / std::format("pass-cost-{:016x}.txt", hash_cache_key(cache_key_));
}

bool PassCostModel::load_cache() {
    if (deterministic_) return false;
    const std::filesystem::path path = cache_file_path();
    if (path.empty()) return false;
    std::ifstream f(path);
    if (!f) return false;
    std::string tag, dev, build;
    uint64_t fp = 0;
    PassCostFit cal;
    if (!(f >> tag >> std::hex >> fp >> std::dec >> dev >> build)) return false;
    if (tag != kCacheTag || fp != cache_key_.model_fp || dev != cache_key_.device || build != cache_key_.build_id)
        return false;
    if (!(f >> cal.base_ms >> cal.width_ms >> cal.slot_ms >> cal.depth_ms >> cal.mtp_step_ms >> cal.mtp_fill_ms >>
          cal.dflash_ms >> cal.samples))
        return false;
    if (!valid_fit_numbers(cal) || cal.samples == 0) return false;
    if (!apply_calibration(cal, false)) return false;
    samples_ = cal.samples;
    dirty_ = false;
    return true;
}

bool PassCostModel::save_cache() {
    if (deterministic_) return false;
    const std::filesystem::path path = cache_file_path();
    if (path.empty()) return false;
    if (!ensure_private_dir(path.parent_path())) return false;
    const PassCostFit cur = fit();
    std::ostringstream out;
    out.precision(12);
    out << kCacheTag << ' ' << std::hex << cache_key_.model_fp << std::dec << ' ' << cache_key_.device << ' '
        << cache_key_.build_id << '\n'
        << cur.base_ms << ' ' << cur.width_ms << ' ' << cur.slot_ms << ' ' << cur.depth_ms << ' ' << cur.mtp_step_ms
        << ' ' << cur.mtp_fill_ms << ' ' << cur.dflash_ms << ' ' << cur.samples << '\n';
    const std::filesystem::path tmp =
        path.parent_path() / (path.filename().string() + "." + std::to_string(current_pid()) + ".tmp");
    if (!write_private_file(tmp, out.str()) || !atomic_replace(tmp, path)) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return false;
    }
    since_save_ = 0;
    dirty_ = false;
    return true;
}

void PassCostModel::maybe_save_cache() {
    if (!deterministic_ && dirty_ && samples_ >= 16 && since_save_ >= kSaveInterval) save_cache();
}

void PassCostModel::save_cache_if_dirty() {
    if (!deterministic_ && dirty_ && samples_ >= kMinBlendSamples) save_cache();
}

}  // namespace tona::server
