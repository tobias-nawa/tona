// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Background SSD writer for prompt-cache checkpoints
#include "server/disk_writer.h"

#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__)
#include <pthread/qos.h>
#elif defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <format>
#include <unordered_map>
#include <utility>

#include "server/cache/checkpoint_policy.h"
#include "server/cache/image_tags.h"
#include "server/checkpoint_file.h"

namespace tona::server {

namespace {

// Lowers the checkpoint writer thread's CPU and I/O priority so SSD flushes never stall builds or interactive apps.
struct BackgroundIoGuard {
    BackgroundIoGuard() {
#if defined(_WIN32)
        active_ = ::SetThreadPriority(::GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN) != 0;
#elif defined(__APPLE__)
        (void)::pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);
#elif defined(__linux__)
        (void)::setpriority(PRIO_PROCESS, 0, 10);
#ifdef SYS_ioprio_set
        // Linux ioprio encoding: IOPRIO_WHO_PROCESS=1, IOPRIO_CLASS_IDLE=3 << 13 (linux/ioprio.h).
        constexpr long kWhoProcess = 1;
        constexpr long kIdleClass = 3L << 13;
        (void)::syscall(SYS_ioprio_set, kWhoProcess, 0L, kIdleClass);
#endif
#endif
    }
    ~BackgroundIoGuard() {
#if defined(_WIN32)
        if (active_) (void)::SetThreadPriority(::GetCurrentThread(), THREAD_MODE_BACKGROUND_END);
#endif
    }
    BackgroundIoGuard(const BackgroundIoGuard&) = delete;
    BackgroundIoGuard& operator=(const BackgroundIoGuard&) = delete;
#if defined(_WIN32)
    bool active_ = false;
#endif
};

bool is_prefix(const std::vector<int32_t>& prefix, const std::vector<int32_t>& full) {
    return prefix.size() <= full.size() && std::equal(prefix.begin(), prefix.end(), full.begin());
}

std::string base_name(const std::string& p) { return std::filesystem::path(p).filename().string(); }

struct SegFile {
    std::string path;
    uintmax_t size = 0;
};

struct BinFile {
    std::filesystem::file_time_type mtime;
    std::string path;
    std::string filename;
    uintmax_t size = 0;
    std::vector<std::string> seg_names;
};

struct DiskInventory {
    std::vector<BinFile> bins;
    std::unordered_map<std::string, SegFile> seg_files;  // keyed by basename (platform separator agnostic)
    std::unordered_map<std::string, int> seg_refs;       // keyed by basename
    uintmax_t total = 0;
};

// The fingerprint a cache file carries in the first 16 characters of its name ("<fp>-<hash>.bin"), 0 when it has none
uint64_t name_fingerprint(const std::string& name) {
    if (name.size() < 17 || name[16] != '-') return 0;
    uint64_t v = 0;
    for (size_t i = 0; i < 16; ++i) {
        const char c = name[i];
        const int d = c >= '0' && c <= '9' ? c - '0' : (c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1);
        if (d < 0) return 0;
        v = (v << 4) | static_cast<uint64_t>(d);
    }
    return v;
}

// Every .bin and .seg of the folder counts toward the limit, those of another fingerprint as well (another model, or
// this model before its cache format changed). A .bin keeps the segments named in it under its own fingerprint, so when
// the limit evicts it its segments go with it and nothing of an old format stays on the disk.
DiskInventory scan_disk_inventory(const std::string& dir) {
    DiskInventory inv;
    std::error_code ec;
    for (const auto& f : std::filesystem::directory_iterator(dir, ec)) {
        const auto ext = f.path().extension();
        if (ext != ".bin" && ext != ".seg") continue;
        std::error_code fec;
        const auto sz = f.file_size(fec);
        if (fec) continue;
        const std::string p = f.path().string();
        const std::string name = f.path().filename().string();
        inv.total += sz;
        if (ext == ".seg") {
            inv.seg_files[name] = {p, sz};
            continue;
        }
        const auto mtime = f.last_write_time(fec);
        if (fec) continue;
        BinFile bf{mtime, p, name, sz, {}};
        const uint64_t fp = name_fingerprint(name);
        std::vector<SegHash> ids;
        if (fp != 0 && read_checkpoint_seg_refs(p, fp, ids)) {
            for (const SegHash& id : ids) {
                const std::string sn = segment_filename(fp, id);
                bf.seg_names.push_back(sn);
                inv.seg_refs[sn]++;
            }
        }
        inv.bins.push_back(std::move(bf));
    }
    return inv;
}

void drop_file_and_account(const std::string& path, uintmax_t sz, uintmax_t& total) {
    std::error_code rec;
    if (std::filesystem::remove(path, rec) && !rec) total = total >= sz ? total - sz : 0;
}

}  // namespace

DiskCacheWriter::~DiskCacheWriter() { stop(false); }

void DiskCacheWriter::start(std::string dir, uint64_t fingerprint, double disk_gb, std::vector<OnDisk> initial,
                            backend::SnapLayout layout, size_t min_prefix_tokens) {
    stop(false);
    std::lock_guard<std::mutex> lock(mu_);
    dir_ = std::move(dir);
    fingerprint_ = fingerprint;
    disk_gb_ = disk_gb;
    layout_ = std::move(layout);
    min_prefix_tokens_ = min_prefix_tokens;
    entries_ = std::move(initial);
    index_ = dir_.empty() ? nullptr : tag_index(dir_);
    pending_.clear();
    queue_.clear();
    stop_ = false;
    writing_ = false;
    transient_ = false;
    abort_ = false;
    write_rate_ = 0;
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
            transient_ = writing_ && transient_;
        }
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    std::lock_guard<std::mutex> lock(mu_);
    running_ = false;
}

bool DiskCacheWriter::wait_idle_until(std::chrono::steady_clock::time_point until) {
    std::unique_lock<std::mutex> lock(mu_);
    return done_cv_.wait_until(lock, until, [&] { return queue_.empty() && !writing_; });
}

void DiskCacheWriter::abort_writes() {
    std::unique_lock<std::mutex> lock(mu_);
    abort_ = true;
    for (const Job& j : queue_) std::erase_if(pending_, [&](const Pending& p) { return p.path == j.path; });
    queue_.clear();
    transient_ = writing_ && transient_;
}

double DiskCacheWriter::write_bytes_s() const {
    std::lock_guard<std::mutex> lock(mu_);
    return write_rate_;
}

void DiskCacheWriter::flush() {
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [&] { return queue_.empty() && !writing_; });
}

bool DiskCacheWriter::has_locked(const std::string& path, const std::vector<int32_t>& tokens,
                                 const std::vector<backend::ImageTag>& images) const {
    const std::string name = base_name(path);
    for (const OnDisk& d : entries_)
        if (base_name(d.path) == name || (d.tokens == tokens && d.images == images)) return true;
    for (const Pending& p : pending_)
        if (base_name(p.path) == name || (p.tokens == tokens && p.images == images)) return true;
    return false;
}

bool DiskCacheWriter::has_or_pending(const std::vector<int32_t>& tokens,
                                     const std::vector<backend::ImageTag>& images) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (!running_ || dir_.empty()) return true;
    const std::string path = checkpoint_path(dir_, fingerprint_, tokens, images);
    return has_locked(path, tokens, images);
}

bool DiskCacheWriter::enqueue(backend::HostSnap snap, std::vector<float> logits) {
    SharedSnap sh;
    sh.local = std::move(snap);
    return enqueue_shared(std::move(sh), std::move(logits));
}

bool DiskCacheWriter::transient_free() const {
    std::lock_guard<std::mutex> lock(mu_);
    return running_ && !stop_ && !abort_ && !transient_ && queue_.size() < MAX_QUEUED;
}

bool DiskCacheWriter::enqueue_transient(backend::HostSnap snap, std::vector<float> logits) {
    SharedSnap sh;
    sh.local = std::move(snap);
    return enqueue_shared(std::move(sh), std::move(logits), true);
}

bool DiskCacheWriter::enqueue_shared(SharedSnap snap, std::vector<float> logits) {
    return enqueue_shared(std::move(snap), std::move(logits), false);
}

bool DiskCacheWriter::enqueue_shared(SharedSnap snap, std::vector<float> logits, bool transient) {
    std::lock_guard<std::mutex> lock(mu_);
    if (transient && transient_) return false;
    if (!running_ || stop_ || abort_ || dir_.empty()) return false;
    const ChatMark mark = mark_ ? mark_() : ChatMark{};
    if (mark.nostore) return false;  // tona_store: false
    const std::string path = checkpoint_path(dir_, fingerprint_, snap.local.tokens, snap.local.image_tags);
    note_owner(path, mark.tags, &snap);
    // The name is a 64-bit hash of the tokens and image digests: an existing valid or pending file under it is the
    // same prompt (nothing to do) or a collision (must not be overwritten, a client could aim at another prompt's
    // checkpoint).
    if (has_locked(path, snap.local.tokens, snap.local.image_tags)) return false;
    if (queue_.size() >= MAX_QUEUED) return false;
    pending_.push_back({path, snap.local.tokens, snap.local.image_tags});
    queue_.push_back({path, std::move(snap), std::move(logits), transient});
    transient_ |= transient;
    cv_.notify_one();
    return true;
}

std::optional<OnDisk> DiskCacheWriter::find_best(const std::vector<int32_t>& prompt, size_t min_len,
                                                 const std::vector<backend::ImageTag>& want) const {
    std::lock_guard<std::mutex> lock(mu_);
    const OnDisk* best = nullptr;
    size_t best_len = min_len;
    for (const OnDisk& d : entries_) {
        const bool usable = d.logits || d.tokens.size() < prompt.size();
        if (d.tokens.size() > best_len && usable && is_prefix(d.tokens, prompt) &&
            image_prefix_ok(d.images, want, d.tokens.size())) {
            best = &d;
            best_len = d.tokens.size();
        }
    }
    if (!best) return std::nullopt;
    return *best;
}

void DiskCacheWriter::erase(const std::string& path) {
    std::lock_guard<std::mutex> lock(mu_);
    const std::string name = base_name(path);
    std::erase_if(entries_, [&](const OnDisk& d) { return base_name(d.path) == name; });
}

size_t DiskCacheWriter::count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return entries_.size();
}

void DiskCacheWriter::worker_loop() {
    const BackgroundIoGuard bg_io;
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
        const bool transient = job.transient;
        const std::string path = job.path;
        process_job(job);
        job = Job{};  // the snapshot is freed here, before the next transient one may be taken
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (transient) transient_ = false;
            std::erase_if(pending_, [&](const Pending& p) { return p.path == path; });
            writing_ = false;
            if (queue_.empty()) done_cv_.notify_all();
        }
    }
}

bool DiskCacheWriter::write_segments(const SharedSnap& snap) const {
    for (const auto& seg : snap.segments) {
        const std::string sp = segment_path(dir_, fingerprint_, seg->id);
        if (valid_segment_file(sp, fingerprint_, *seg, layout_)) continue;
        const std::string tmp = sp + ".tmp";
        if (!write_segment_file(tmp, fingerprint_, *seg, layout_)) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return false;
        }
        std::error_code rc;
        std::filesystem::rename(tmp, sp, rc);
        if (rc) {
            std::filesystem::remove(tmp, rc);
            return false;
        }
    }
    return true;
}

// The file of a job at `tmp`: segments and a file that refers to them, or one whole file in pieces that a stop can
// cancel
bool DiskCacheWriter::write_job_file(Job& job, const std::string& tmp, bool with_images) {
    const std::function<bool()> cancel = [this] { return abort_.load(std::memory_order_acquire); };
    if (cancel()) return false;  // a stop that ran out of time: nothing is begun
    if (job.snap.shared() && layout_.splittable() && !with_images)
        return write_segments(job.snap) && write_shared_checkpoint(tmp, fingerprint_, job.logits, job.snap, layout_);
    if (!job.snap.shared()) return write_checkpoint(tmp, fingerprint_, job.logits, job.snap.local, cancel);
    return write_checkpoint(tmp, fingerprint_, job.logits, materialize_snap(job.snap, layout_), cancel);
}

// The write rate that a stop plans with: moving average of file size over writing time
void DiskCacheWriter::note_write_rate(const std::string& tmp, double secs) {
    std::error_code ec;
    const auto bytes = std::filesystem::file_size(tmp, ec);
    if (ec || bytes == 0 || secs <= 0) return;
    const std::lock_guard<std::mutex> lock(mu_);
    const double rate = static_cast<double>(bytes) / secs, a = CheckpointPolicy::kEmaAlpha;
    write_rate_ = write_rate_ > 0 ? (1.0 - a) * write_rate_ + a * rate : rate;
}

void DiskCacheWriter::process_job(Job& job) {
    const std::lock_guard<std::mutex> files(file_mu_);
    if (forgotten(job.path)) return;  // its chat was deleted while the job waited
    const std::string tmp = job.path + ".tmp";
    // Segment files are named by the token ids alone, so a prefix with images would be shared by images that only
    // agree on the 30-bit ids; such checkpoints are written whole
    const bool with_images = !job.snap.local.image_tags.empty();
    if (layout_.splittable() && !with_images && !job.transient)
        promote_suffix_to_segment(job.snap, layout_, fingerprint_, min_prefix_tokens_);
    // Segments cut here belong to the chats of the file that refers to them; the index learns them before they exist
    if (index_ && job.snap.shared()) note_owner(job.path, index_->tags_of(base_name(job.path)), &job.snap);
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = write_job_file(job, tmp, with_images);
    if (ok) note_write_rate(tmp, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (!ok) {
        if (!abort_.load(std::memory_order_acquire)) fprintf(stderr, "Checkpoint not written: %s\n", job.path.c_str());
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
    publish(job.path, std::move(job.snap.local.tokens), !job.logits.empty(), std::move(job.snap.local.image_tags));
}

// A finished file: makes room under the limit and enters the index
void DiskCacheWriter::publish(const std::string& path, std::vector<int32_t> tokens, bool logits,
                              std::vector<backend::ImageTag> images) {
    const std::vector<std::string> removed = prune_files(path);
    std::lock_guard<std::mutex> lock(mu_);
    entries_.push_back({path, std::move(tokens), logits, std::move(images)});
    for (const std::string& name : removed)
        std::erase_if(entries_, [&](const OnDisk& d) { return base_name(d.path) == name; });
}

std::optional<std::string> DiskCacheWriter::reserve(const std::vector<int32_t>& tokens,
                                                    const std::vector<backend::ImageTag>& images) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!running_ || stop_ || dir_.empty()) return std::nullopt;
    const ChatMark mark = mark_ ? mark_() : ChatMark{};
    if (mark.nostore) return std::nullopt;  // tona_store: false
    std::string path = checkpoint_path(dir_, fingerprint_, tokens, images);
    note_owner(path, mark.tags, nullptr);
    if (has_locked(path, tokens, images)) return std::nullopt;
    pending_.push_back({path, tokens, images});
    return path;
}

// With file_mu_ held: the file `path`.tmp becomes `path` (ok) or goes away, the name is free again, the entry is
// indexed
bool DiskCacheWriter::seal(const std::string& path, bool ok, const std::vector<int32_t>& tokens, bool logits,
                           const std::vector<backend::ImageTag>& images) {
    const std::string tmp = path + ".tmp";
    std::error_code ec;
    if (ok && forgotten(path)) ok = false;  // its chat was deleted while the file was written
    if (ok) {
        std::filesystem::rename(tmp, path, ec);
        ok = !ec;
    }
    if (!ok) {
        std::filesystem::remove(tmp, ec);
        fprintf(stderr, "Checkpoint not written: %s\n", path.c_str());
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        std::erase_if(pending_, [&](const Pending& p) { return p.path == path; });
    }
    if (ok) publish(path, tokens, logits, images);
    return ok;
}

bool DiskCacheWriter::write_now(const std::vector<int32_t>& tokens, const std::vector<backend::ImageTag>& images,
                                bool logits, const std::function<bool(const std::string&)>& write) {
    const std::optional<std::string> path = reserve(tokens, images);
    if (!path) return false;
    const std::lock_guard<std::mutex> files(file_mu_);
    return seal(*path, write(*path + ".tmp"), tokens, logits, images);
}

std::optional<std::string> DiskCacheWriter::open_file(const std::vector<int32_t>& tokens,
                                                      const std::vector<backend::ImageTag>& images) {
    return reserve(tokens, images);
}

bool DiskCacheWriter::close_file(const std::string& path, bool ok, const std::vector<int32_t>& tokens, bool logits,
                                 const std::vector<backend::ImageTag>& images) {
    const std::lock_guard<std::mutex> files(file_mu_);
    return seal(path, ok, tokens, logits, images);
}

// Makes room: deletes orphaned .seg files first, then the longest unused .bin files (modification time, renewed on
// read) along with any .seg files whose on-disk refcount drops to zero, until the deduplicated limit holds.
std::vector<std::string> DiskCacheWriter::prune_files(const std::string& keep_path) const {
    DiskInventory inv = scan_disk_inventory(dir_);
    // Orphans are only dropped for this fingerprint: a segment of another one may be in flight (written before its
    // .bin)
    const std::string own_prefix = std::format("{:016x}-", fingerprint_);
    for (const auto& [name, sf] : inv.seg_files) {
        if (name.starts_with(own_prefix) && inv.seg_refs[name] == 0) drop_file_and_account(sf.path, sf.size, inv.total);
    }
    const std::string keep_name = base_name(keep_path);
    std::sort(inv.bins.begin(), inv.bins.end(), [](const BinFile& a, const BinFile& b) { return a.mtime < b.mtime; });
    std::vector<std::string> removed;
    for (const BinFile& bf : inv.bins) {
        if (static_cast<double>(inv.total) <= disk_gb_ * 1e9) break;
        if (bf.filename == keep_name) continue;
        std::error_code rec;
        if (!std::filesystem::remove(bf.path, rec) || rec) continue;
        inv.total = inv.total >= bf.size ? inv.total - bf.size : 0;
        removed.push_back(bf.filename);
        for (const std::string& sn : bf.seg_names) {
            if (--inv.seg_refs[sn] == 0) {
                const auto it = inv.seg_files.find(sn);
                if (it != inv.seg_files.end()) drop_file_and_account(it->second.path, it->second.size, inv.total);
            }
        }
    }
    return removed;
}

}  // namespace tona::server
