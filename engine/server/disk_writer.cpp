// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Background SSD writer for prompt-cache checkpoints
#include "server/disk_writer.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <utility>

#include "server/checkpoint_file.h"

namespace tona::server {

namespace {

bool is_prefix(const std::vector<int32_t>& prefix, const std::vector<int32_t>& full) {
    return prefix.size() <= full.size() && std::equal(prefix.begin(), prefix.end(), full.begin());
}

}  // namespace

DiskCacheWriter::~DiskCacheWriter() { stop(false); }

void DiskCacheWriter::start(std::string dir, uint64_t fingerprint, double disk_gb, std::vector<OnDisk> initial) {
    stop(false);
    std::lock_guard<std::mutex> lock(mu_);
    dir_ = std::move(dir);
    fingerprint_ = fingerprint;
    disk_gb_ = disk_gb;
    entries_ = std::move(initial);
    pending_.clear();
    queue_.clear();
    stop_ = false;
    writing_ = false;
    if (!dir_.empty()) {
        running_ = true;
        worker_ = std::thread(&DiskCacheWriter::worker_loop, this);
    }
}

void DiskCacheWriter::stop(bool drain) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!running_) return;
        stop_ = true;
        if (!drain) {
            for (const Job& j : queue_) std::erase_if(pending_, [&](const Pending& p) { return p.path == j.path; });
            queue_.clear();
        }
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    std::lock_guard<std::mutex> lock(mu_);
    running_ = false;
}

void DiskCacheWriter::flush() {
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [&] { return queue_.empty() && !writing_; });
}

bool DiskCacheWriter::has_locked(const std::string& path, const std::vector<int32_t>& tokens) const {
    for (const OnDisk& d : entries_)
        if (d.path == path || d.tokens == tokens) return true;
    for (const Pending& p : pending_)
        if (p.path == path || p.tokens == tokens) return true;
    return false;
}

bool DiskCacheWriter::has_or_pending(const std::vector<int32_t>& tokens) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (!running_ || dir_.empty()) return true;
    const std::string path = checkpoint_path(dir_, fingerprint_, tokens);
    return has_locked(path, tokens);
}

bool DiskCacheWriter::enqueue(backend::HostSnap snap, std::vector<float> logits) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!running_ || stop_ || dir_.empty()) return false;
    const std::string path = checkpoint_path(dir_, fingerprint_, snap.tokens);
    // The name is a 64-bit hash of the tokens: an existing valid or pending file under it is the same prompt
    // (nothing to do) or a collision (must not be overwritten, a client could aim at another prompt's checkpoint).
    if (has_locked(path, snap.tokens)) return false;
    if (queue_.size() >= MAX_QUEUED) return false;
    pending_.push_back({path, snap.tokens});
    queue_.push_back({path, std::move(snap), std::move(logits)});
    cv_.notify_one();
    return true;
}

std::optional<OnDisk> DiskCacheWriter::find_best(const std::vector<int32_t>& prompt, size_t min_len) const {
    std::lock_guard<std::mutex> lock(mu_);
    const OnDisk* best = nullptr;
    size_t best_len = min_len;
    for (const OnDisk& d : entries_) {
        const bool usable = d.logits || d.tokens.size() < prompt.size();
        if (d.tokens.size() > best_len && usable && is_prefix(d.tokens, prompt)) {
            best = &d;
            best_len = d.tokens.size();
        }
    }
    if (!best) return std::nullopt;
    return *best;
}

void DiskCacheWriter::erase(const std::string& path) {
    std::lock_guard<std::mutex> lock(mu_);
    std::erase_if(entries_, [&](const OnDisk& d) { return d.path == path; });
}

size_t DiskCacheWriter::count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return entries_.size();
}

void DiskCacheWriter::worker_loop() {
    while (true) {
        Job job;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [&] { return !queue_.empty() || stop_; });
            if (queue_.empty()) break;
            job = std::move(queue_.front());
            queue_.pop_front();
            writing_ = true;
        }
        process_job(job);
        {
            std::lock_guard<std::mutex> lock(mu_);
            std::erase_if(pending_, [&](const Pending& p) { return p.path == job.path; });
            writing_ = false;
            if (queue_.empty()) done_cv_.notify_all();
        }
    }
}

void DiskCacheWriter::process_job(Job& job) {
    const std::string tmp = job.path + ".tmp";
    if (!write_checkpoint(tmp, fingerprint_, job.logits, job.snap)) {
        fprintf(stderr, "Checkpoint not written: %s\n", job.path.c_str());
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return;
    }
    std::error_code rc;
    std::filesystem::rename(tmp, job.path, rc);
    if (rc) {
        fprintf(stderr, "Checkpoint not renamed: %s (%s)\n", job.path.c_str(), rc.message().c_str());
        std::filesystem::remove(tmp, rc);
        return;
    }
    const std::vector<std::string> removed = prune_files(job.path);
    std::lock_guard<std::mutex> lock(mu_);
    entries_.push_back({job.path, std::move(job.snap.tokens), !job.logits.empty()});
    for (const std::string& p : removed) std::erase_if(entries_, [&](const OnDisk& d) { return d.path == p; });
}

// Makes room: deletes the longest unused files (modification time, renewed on read) until the limit holds
std::vector<std::string> DiskCacheWriter::prune_files(const std::string& keep_path) const {
    std::vector<std::pair<std::filesystem::file_time_type, std::string>> files;
    uintmax_t total = 0;
    std::error_code ec;
    for (const auto& f : std::filesystem::directory_iterator(dir_, ec)) {
        if (f.path().extension() != ".bin") continue;
        std::error_code fec;
        const auto mtime = f.last_write_time(fec);
        const auto sz = f.file_size(fec);
        if (!fec) {
            files.emplace_back(mtime, f.path().string());
            total += sz;
        }
    }
    std::sort(files.begin(), files.end());
    std::vector<std::string> removed;
    for (const auto& [t, p] : files) {
        if (static_cast<double>(total) <= disk_gb_ * 1e9) break;
        if (p == keep_path) continue;
        std::error_code sec;
        const auto sz = std::filesystem::file_size(p, sec);
        std::error_code rec;
        std::filesystem::remove(p, rec);
        if (!rec) {
            if (!sec && total >= sz) total -= sz;
            removed.push_back(p);
        }
    }
    return removed;
}

}  // namespace tona::server
