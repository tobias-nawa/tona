// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Thread-safe background job registry for Tona API v1 (/tona/v1/jobs, #69).
// Tracks queued, running, completed, failed, and cancelled jobs with cooperative cancellation flags and bounded
// finished-job history.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "models/chat/chat.h"

namespace tona::server {

enum class BgJobStatus { Queued, Running, Completed, Failed, Cancelled };

const char* bg_job_status_name(BgJobStatus status);
bool is_terminal_job_status(BgJobStatus status);
bool is_valid_job_kind(std::string_view kind);

struct BgJobSnapshot {
    std::string id;
    std::string kind;
    std::string label;
    BgJobStatus status = BgJobStatus::Queued;
    double progress = 0.0;
    std::string message;
    int64_t created_at = 0;
    int64_t updated_at = 0;
    json result = nullptr;
    std::string error;
    bool cancel_requested = false;
};

json bg_job_json(const BgJobSnapshot& job);

enum class CancelJobResult { Cancelled, AlreadyFinished, NotFound };

class JobStore {
public:
    static constexpr size_t kDefaultMaxFinished = 128;
    static constexpr size_t kDefaultMaxActive = 256;
    static constexpr size_t kMaxLabelBytes = 256;
    static constexpr size_t kMaxMessageBytes = 4096;

    explicit JobStore(size_t max_finished = kDefaultMaxFinished, size_t max_active = kDefaultMaxActive);

    // Creates a queued job and returns its id, or empty string when max_active is reached. If cancel_flag is non-null,
    // writes the shared cooperative cancel flag.
    std::string create(std::string kind, std::string label, std::string message = {},
                       std::shared_ptr<std::atomic<bool>>* cancel_flag = nullptr);

    bool start(const std::string& id, std::string message = {});
    bool update_progress(const std::string& id, double progress, std::string message = {});
    bool complete(const std::string& id, json result = nullptr, std::string message = {});
    bool fail(const std::string& id, std::string error);
    CancelJobResult cancel(const std::string& id, BgJobSnapshot* out_snap = nullptr);

    std::optional<BgJobSnapshot> get(const std::string& id) const;
    std::vector<BgJobSnapshot> list(std::string_view status_filter = {}, std::string_view kind_filter = {}) const;
    size_t active_count() const;
    void clear();

private:
    struct Record {
        BgJobSnapshot snap;
        std::shared_ptr<std::atomic<bool>> cancel_flag;
        uint64_t finished_seq = 0;
    };

    Record* find_locked(const std::string& id);
    const Record* find_locked(const std::string& id) const;
    size_t active_count_locked() const;
    void prune_finished_locked();

    size_t max_finished_ = kDefaultMaxFinished;
    size_t max_active_ = kDefaultMaxActive;
    mutable std::mutex mu_;
    uint64_t next_seq_ = 1;
    uint64_t finished_seq_ = 0;
    std::vector<Record> jobs_;
};

}  // namespace tona::server
