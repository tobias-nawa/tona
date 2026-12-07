// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Background SSD writer for prompt-cache checkpoints: owns the on-disk index and writes/prunes checkpoint files
// off the engine thread so multi-hundred-MB SSD writes never stall active decode or prefill passes.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "core/backend.h"

namespace tona::server {

// Checkpoints on the SSD: path and tokens stay in memory, the snapshot itself is read on demand
struct OnDisk {
    std::string path;
    std::vector<int32_t> tokens;
    bool logits = true;  // false: a checkpoint inside a prompt, useless for exactly this prompt again
};

class DiskCacheWriter {
public:
    static constexpr size_t MAX_QUEUED = 4;  // bounds extra RAM held by queued snapshots if SSD is slower than prefill

    DiskCacheWriter() = default;
    ~DiskCacheWriter();
    DiskCacheWriter(const DiskCacheWriter&) = delete;
    DiskCacheWriter& operator=(const DiskCacheWriter&) = delete;

    // Initializes the on-disk index and starts the background I/O thread for `dir`.
    void start(std::string dir, uint64_t fingerprint, double disk_gb, std::vector<OnDisk> initial);
    // Stops the background thread. When drain is false (default, used on shutdown), unstarted queued writes are
    // dropped while any in-flight write finishes cleanly; when drain is true, queued writes complete first.
    void stop(bool drain = false);
    // Blocks until all queued and in-flight writes finish (used by tests and shutdown).
    void flush();

    // True if a checkpoint with `tokens` is already on disk or queued/in-flight (avoids copying HostSnap).
    bool has_or_pending(const std::vector<int32_t>& tokens) const;
    // Queues a checkpoint write to the background thread. Returns false if disabled, duplicate, or queue is full.
    bool enqueue(backend::HostSnap snap, std::vector<float> logits);

    // Longest on-disk checkpoint that is a prefix of `prompt`, strictly longer than `min_len`, and usable.
    std::optional<OnDisk> find_best(const std::vector<int32_t>& prompt, size_t min_len) const;
    // Removes a broken/unusable entry from the in-memory index.
    void erase(const std::string& path);
    size_t count() const;

private:
    struct Job {
        std::string path;
        backend::HostSnap snap;
        std::vector<float> logits;
    };
    struct Pending {
        std::string path;
        std::vector<int32_t> tokens;
    };

    bool has_locked(const std::string& path, const std::vector<int32_t>& tokens) const;
    void worker_loop();
    void process_job(Job& job);
    std::vector<std::string> prune_files(const std::string& keep_path) const;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::thread worker_;
    std::string dir_;
    uint64_t fingerprint_ = 0;
    double disk_gb_ = 16;
    std::vector<OnDisk> entries_;
    std::vector<Pending> pending_;
    std::deque<Job> queue_;
    bool running_ = false;
    bool stop_ = false;
    bool writing_ = false;
};

}  // namespace tona::server
