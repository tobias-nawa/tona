// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/tona_v1/job_store.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <tuple>
#include <utility>

namespace tona::server {

namespace {

int64_t epoch_now_s() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

double clamp_progress(double p) {
    if (!std::isfinite(p)) return 0.0;
    return std::clamp(p, 0.0, 1.0);
}

std::string clamp_text(std::string s, size_t max_bytes) {
    if (s.size() > max_bytes) s.resize(max_bytes);
    return s;
}

}  // namespace

const char* bg_job_status_name(BgJobStatus status) {
    switch (status) {
        case BgJobStatus::Queued:
            return "queued";
        case BgJobStatus::Running:
            return "running";
        case BgJobStatus::Completed:
            return "completed";
        case BgJobStatus::Failed:
            return "failed";
        case BgJobStatus::Cancelled:
            return "cancelled";
    }
    return "queued";
}

bool is_terminal_job_status(BgJobStatus status) {
    return status == BgJobStatus::Completed || status == BgJobStatus::Failed || status == BgJobStatus::Cancelled;
}

bool is_valid_job_kind(std::string_view kind) {
    return kind == "transcription" || kind == "document_ingest" || kind == "vision" || kind == "index_build" ||
           kind == "custom";
}

json bg_job_json(const BgJobSnapshot& job) {
    return {{"id", job.id},
            {"kind", job.kind},
            {"label", job.label},
            {"status", bg_job_status_name(job.status)},
            {"progress", job.progress},
            {"message", job.message},
            {"created_at", job.created_at},
            {"updated_at", job.updated_at},
            {"result", job.result},
            {"error", job.error.empty() ? json(nullptr) : json(job.error)}};
}

JobStore::JobStore(size_t max_finished, size_t max_active)
    : max_finished_(std::max<size_t>(1, max_finished)), max_active_(std::max<size_t>(1, max_active)) {}

size_t JobStore::active_count_locked() const {
    size_t n = 0;
    for (const auto& rec : jobs_) {
        if (!is_terminal_job_status(rec.snap.status)) n++;
    }
    return n;
}

JobStore::Record* JobStore::find_locked(const std::string& id) {
    for (auto& rec : jobs_) {
        if (rec.snap.id == id) return &rec;
    }
    return nullptr;
}

const JobStore::Record* JobStore::find_locked(const std::string& id) const {
    for (const auto& rec : jobs_) {
        if (rec.snap.id == id) return &rec;
    }
    return nullptr;
}

void JobStore::prune_finished_locked() {
    std::vector<size_t> finished_idx;
    for (size_t i = 0; i < jobs_.size(); ++i) {
        if (is_terminal_job_status(jobs_[i].snap.status)) finished_idx.push_back(i);
    }
    if (finished_idx.size() <= max_finished_) return;
    const size_t to_drop = finished_idx.size() - max_finished_;
    std::partial_sort(finished_idx.begin(), finished_idx.begin() + static_cast<std::ptrdiff_t>(to_drop),
                      finished_idx.end(), [this](size_t a, size_t b) {
                          const auto& ra = jobs_[a];
                          const auto& rb = jobs_[b];
                          return std::tie(ra.snap.updated_at, ra.finished_seq) <
                                 std::tie(rb.snap.updated_at, rb.finished_seq);
                      });
    std::vector<bool> drop(jobs_.size(), false);
    for (size_t i = 0; i < to_drop; ++i) drop[finished_idx[i]] = true;
    std::vector<Record> kept;
    kept.reserve(jobs_.size() - to_drop);
    for (size_t i = 0; i < jobs_.size(); ++i) {
        if (!drop[i]) kept.push_back(std::move(jobs_[i]));
    }
    jobs_ = std::move(kept);
}

std::string JobStore::create(std::string kind, std::string label, std::string message,
                             std::shared_ptr<std::atomic<bool>>* cancel_flag) {
    std::lock_guard lk(mu_);
    if (active_count_locked() >= max_active_) return {};
    const int64_t now = epoch_now_s();
    Record rec;
    rec.snap.id = "job-" + std::to_string(next_seq_++);
    rec.snap.kind = kind.empty() ? "custom" : std::move(kind);
    rec.snap.label = clamp_text(std::move(label), kMaxLabelBytes);
    rec.snap.status = BgJobStatus::Queued;
    rec.snap.progress = 0.0;
    rec.snap.message = clamp_text(std::move(message), kMaxMessageBytes);
    rec.snap.created_at = now;
    rec.snap.updated_at = now;
    rec.cancel_flag = std::make_shared<std::atomic<bool>>(false);
    if (cancel_flag) *cancel_flag = rec.cancel_flag;
    std::string id = rec.snap.id;
    jobs_.push_back(std::move(rec));
    return id;
}

bool JobStore::start(const std::string& id, std::string message) {
    std::lock_guard lk(mu_);
    Record* rec = find_locked(id);
    if (!rec || is_terminal_job_status(rec->snap.status)) return false;
    rec->snap.status = BgJobStatus::Running;
    if (!message.empty()) rec->snap.message = clamp_text(std::move(message), kMaxMessageBytes);
    rec->snap.updated_at = epoch_now_s();
    return true;
}

bool JobStore::update_progress(const std::string& id, double progress, std::string message) {
    std::lock_guard lk(mu_);
    Record* rec = find_locked(id);
    if (!rec || is_terminal_job_status(rec->snap.status)) return false;
    if (rec->snap.status == BgJobStatus::Queued) rec->snap.status = BgJobStatus::Running;
    rec->snap.progress = clamp_progress(progress);
    if (!message.empty()) rec->snap.message = clamp_text(std::move(message), kMaxMessageBytes);
    rec->snap.updated_at = epoch_now_s();
    return true;
}

bool JobStore::complete(const std::string& id, json result, std::string message) {
    std::lock_guard lk(mu_);
    Record* rec = find_locked(id);
    if (!rec || is_terminal_job_status(rec->snap.status)) return false;
    rec->snap.status = BgJobStatus::Completed;
    rec->snap.progress = 1.0;
    rec->snap.result = std::move(result);
    if (!message.empty()) rec->snap.message = clamp_text(std::move(message), kMaxMessageBytes);
    rec->snap.updated_at = epoch_now_s();
    rec->finished_seq = ++finished_seq_;
    prune_finished_locked();
    return true;
}

bool JobStore::fail(const std::string& id, std::string error) {
    std::lock_guard lk(mu_);
    Record* rec = find_locked(id);
    if (!rec || is_terminal_job_status(rec->snap.status)) return false;
    rec->snap.status = BgJobStatus::Failed;
    rec->snap.error = clamp_text(std::move(error), kMaxMessageBytes);
    rec->snap.updated_at = epoch_now_s();
    rec->finished_seq = ++finished_seq_;
    prune_finished_locked();
    return true;
}

CancelJobResult JobStore::cancel(const std::string& id, BgJobSnapshot* out_snap) {
    std::lock_guard lk(mu_);
    Record* rec = find_locked(id);
    if (!rec) return CancelJobResult::NotFound;
    if (is_terminal_job_status(rec->snap.status)) {
        if (out_snap) *out_snap = rec->snap;
        return CancelJobResult::AlreadyFinished;
    }
    rec->cancel_flag->store(true, std::memory_order_release);
    rec->snap.cancel_requested = true;
    rec->snap.status = BgJobStatus::Cancelled;
    rec->snap.updated_at = epoch_now_s();
    rec->finished_seq = ++finished_seq_;
    if (out_snap) *out_snap = rec->snap;
    prune_finished_locked();
    return CancelJobResult::Cancelled;
}

std::optional<BgJobSnapshot> JobStore::get(const std::string& id) const {
    std::lock_guard lk(mu_);
    const Record* rec = find_locked(id);
    if (!rec) return std::nullopt;
    return rec->snap;
}

std::vector<BgJobSnapshot> JobStore::list(std::string_view status_filter, std::string_view kind_filter) const {
    std::lock_guard lk(mu_);
    std::vector<BgJobSnapshot> out;
    out.reserve(jobs_.size());
    for (auto it = jobs_.rbegin(); it != jobs_.rend(); ++it) {
        if (!status_filter.empty() && status_filter != bg_job_status_name(it->snap.status)) continue;
        if (!kind_filter.empty() && kind_filter != it->snap.kind) continue;
        out.push_back(it->snap);
    }
    return out;
}

size_t JobStore::active_count() const {
    std::lock_guard lk(mu_);
    return active_count_locked();
}

void JobStore::clear() {
    std::lock_guard lk(mu_);
    jobs_.clear();
}

}  // namespace tona::server
