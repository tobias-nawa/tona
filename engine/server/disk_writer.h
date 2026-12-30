// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Background SSD writer for prompt-cache checkpoints: owns the on-disk index and writes/prunes checkpoint files
// off the engine thread so multi-hundred-MB SSD writes never stall active decode or prefill passes.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "core/backend_types.h"
#include "server/cache/chat_tags.h"
#include "server/cache/forget_files.h"
#include "server/cache/prefix_store.h"

namespace tona::server {

// Checkpoints on the SSD: path and tokens stay in memory, the snapshot itself is read on demand
struct OnDisk {
    std::string path;
    std::vector<int32_t> tokens;
    bool logits = true;  // false: a checkpoint inside a prompt, useless for exactly this prompt again
    std::vector<backend::ImageTag> images;  // full digests of the images among `tokens`
};

class DiskCacheWriter {
public:
    static constexpr size_t MAX_QUEUED = 4;  // bounds extra RAM held by queued snapshots if SSD is slower than prefill

    DiskCacheWriter() = default;
    ~DiskCacheWriter();
    DiskCacheWriter(const DiskCacheWriter&) = delete;
    DiskCacheWriter& operator=(const DiskCacheWriter&) = delete;

    // Initializes the on-disk index and starts the background I/O thread for `dir`.
    // When `layout.splittable()` is true, checkpoints >= `min_prefix_tokens` are written in v5 format with shared
    // .seg prefix files; otherwise self-contained v4 files are written.
    void start(std::string dir, uint64_t fingerprint, double disk_gb, std::vector<OnDisk> initial,
               backend::SnapLayout layout = {}, size_t min_prefix_tokens = kDefaultMinPrefixTokens);
    // Stops the background thread. When drain is false (default, used on shutdown), unstarted queued writes are
    // dropped while any in-flight write finishes cleanly; when drain is true, queued writes complete first.
    void stop(bool drain = false);
    // Blocks until all queued and in-flight writes finish (used by tests and shutdown).
    void flush();
    // Blocks until the queue is empty and nothing is being written, or `until`; true if idle. A server that stops waits
    // here for the files it queued, within the time its service manager gives it.
    bool wait_idle_until(std::chrono::steady_clock::time_point until);
    // Drops the queued writes and cancels the one in flight (no file, no .tmp is left); later writes are refused until
    // the writer is started again, so a stop that ran out of time ends at once.
    void abort_writes();
    // Bytes per second of the files written so far (moving average of file size over writing time); 0 before the first
    double write_bytes_s() const;

    // True if a checkpoint with `tokens` is already on disk or queued/in-flight (avoids copying HostSnap).
    bool has_or_pending(const std::vector<int32_t>& tokens, const std::vector<backend::ImageTag>& images = {}) const;
    // Queues a checkpoint write to the background thread. Returns false if disabled, duplicate, or queue is full.
    bool enqueue(backend::HostSnap snap, std::vector<float> logits);
    // A snapshot that lives only for this write: at most one at a time (transient_free), written whole without the
    // copies of the shared-segment split, freed right after the write. False if refused like enqueue.
    bool enqueue_transient(backend::HostSnap snap, std::vector<float> logits);
    // Writes a checkpoint of `tokens` on the calling thread: `write` fills the temp file it is given (the engine thread
    // reads the backend in pieces there), then the file is renamed, pruned and indexed like a queued one. False, with
    // no file left, if disabled, duplicate, or `write` failed.
    bool write_now(const std::vector<int32_t>& tokens, const std::vector<backend::ImageTag>& images, bool logits,
                   const std::function<bool(const std::string&)>& write);
    // A file written over several calls on the calling thread (cache/pieces_job.h): open_file reserves the name like
    // write_now and returns the path, the caller writes `path`.tmp and ends with close_file, which renames and indexes
    // it (ok) or removes it. The file lock is held only inside close_file, never between the calls.
    std::optional<std::string> open_file(const std::vector<int32_t>& tokens,
                                         const std::vector<backend::ImageTag>& images);
    bool close_file(const std::string& path, bool ok, const std::vector<int32_t>& tokens, bool logits,
                    const std::vector<backend::ImageTag>& images);
    // True if no transient snapshot is queued or being written and the queue has room
    bool transient_free() const;
    // Queues a shared-prefix snapshot without copying its refcounted segments.
    bool enqueue_shared(SharedSnap snap, std::vector<float> logits);

    // Longest on-disk checkpoint that is a prefix of `prompt`, strictly longer than `min_len`, and usable. Its images
    // must carry the digests of the prompt's images (`want`): equal token ids alone do not prove equal pixels.
    std::optional<OnDisk> find_best(const std::vector<int32_t>& prompt, size_t min_len,
                                    const std::vector<backend::ImageTag>& want = {}) const;
    // Removes a broken/unusable entry from the in-memory index.
    void erase(const std::string& path);
    // Owning chat tags recorded in tags.idx for `path` (empty when unknown or disabled).
    Tags tags_of(const std::string& path) const;
    // Whose conversation a write is (called under the writer's lock, on the thread that writes); nostore refuses it
    void set_mark_source(std::function<ChatMark()> f);
    // A deleted chat: its files go, and the entries of them. `all`: every file of ours in the folder.
    ForgetStats forget(uint64_t tag, bool all);
    size_t count() const;

private:
    struct Job {
        std::string path;
        SharedSnap snap;
        std::vector<float> logits;
        bool transient = false;
    };
    struct Pending {
        std::string path;
        std::vector<int32_t> tokens;
        std::vector<backend::ImageTag> images;
    };

    bool enqueue_shared(SharedSnap snap, std::vector<float> logits, bool transient);
    std::optional<std::string> reserve(const std::vector<int32_t>& tokens,
                                       const std::vector<backend::ImageTag>& images);
    bool seal(const std::string& path, bool ok, const std::vector<int32_t>& tokens, bool logits,
              const std::vector<backend::ImageTag>& images);
    enum class Match { None, Exact, Collision };
    void note_owner(const std::string& path, const Tags& tags, const SharedSnap* snap) const;
    bool forgotten(const std::string& path) const;
    Match match_locked(const std::string& path, const std::vector<int32_t>& tokens,
                       const std::vector<backend::ImageTag>& images) const;
    bool has_locked(const std::string& path, const std::vector<int32_t>& tokens,
                    const std::vector<backend::ImageTag>& images) const;
    void worker_loop();
    bool write_segments(const SharedSnap& snap) const;
    void process_job(Job& job);
    bool write_job_file(Job& job, const std::string& tmp, bool with_images);
    void note_write_rate(const std::string& tmp, double secs);
    void publish(const std::string& path, std::vector<int32_t> tokens, bool logits,
                 std::vector<backend::ImageTag> images);
    std::vector<std::string> prune_files(const std::string& keep_path) const;

    // The file work of the writer thread and of write_now: segments, file, rename, prune, index. prune_files treats a
    // segment without a .bin as an orphan, so the two must never interleave. The engine thread waits at most for the
    // file the writer thread is writing.
    std::mutex file_mu_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::thread worker_;
    std::string dir_;
    uint64_t fingerprint_ = 0;
    double disk_gb_ = 16;
    backend::SnapLayout layout_;
    size_t min_prefix_tokens_ = kDefaultMinPrefixTokens;
    std::vector<OnDisk> entries_;
    std::shared_ptr<TagIndex> index_;
    std::function<ChatMark()> mark_;
    std::vector<Pending> pending_;
    std::deque<Job> queue_;
    bool running_ = false;
    bool stop_ = false;
    bool writing_ = false;
    bool transient_ = false;          // a transient snapshot is queued or being written
    std::atomic<bool> abort_{false};  // abort_writes: the write in flight stops at its next piece
    double write_rate_ = 0;           // write_bytes_s, under mu_
};

}  // namespace tona::server
