// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Who owns the files of the prompt-cache folder, and removing the files of a deleted chat (#1644)
#include <filesystem>

#include "server/cache/disk_writer.h"
#include "server/checkpoint_file.h"

namespace tona::server {

namespace {
std::string base_name(const std::string& p) { return std::filesystem::path(p).filename().string(); }
}  // namespace

void DiskCacheWriter::set_mark_source(std::function<ChatMark()> f) {
    std::lock_guard<std::mutex> lock(mu_);
    mark_ = std::move(f);
}

// With mu_ held. The index learns the owners before the file exists, so a crash leaves a file that is still forgotten
void DiskCacheWriter::note_owner(const std::string& path, const Tags& tags, const SharedSnap* snap) const {
    if (!index_) return;
    index_->add(base_name(path), tags);
    if (!snap) return;
    for (const auto& seg : snap->segments) index_->add(base_name(segment_path(dir_, fingerprint_, seg->id)), tags);
}

// The index added the file before it was written; an entry that is gone means forget() ran since (with file_mu_ held,
// as forget() takes it, the answer cannot change until the caller is done)
bool DiskCacheWriter::forgotten(const std::string& path) const { return index_ && !index_->knows(base_name(path)); }

Tags DiskCacheWriter::tags_of(const std::string& path) const {
    std::shared_ptr<TagIndex> index;
    {
        std::lock_guard<std::mutex> lock(mu_);
        index = index_;
    }
    return index ? index->tags_of(base_name(path)) : Tags{};
}

// With mu_ held. Distinguishes an exact prompt match (safe to add another chat's tag) from a 64-bit filename hash
// collision (must neither overwrite nor attach the new chat's tag to another prompt's file).
DiskCacheWriter::Match DiskCacheWriter::match_locked(const std::string& path, const std::vector<int32_t>& tokens,
                                                     const std::vector<backend::ImageTag>& images) const {
    const std::string name = base_name(path);
    bool collision = false;
    for (const OnDisk& d : entries_) {
        if (d.tokens == tokens && d.images == images) return Match::Exact;
        if (base_name(d.path) == name) collision = true;
    }
    for (const Pending& p : pending_) {
        if (p.tokens == tokens && p.images == images) return Match::Exact;
        if (base_name(p.path) == name) collision = true;
    }
    return collision ? Match::Collision : Match::None;
}

ForgetStats DiskCacheWriter::forget(uint64_t tag, bool all) {
    std::lock_guard<std::mutex> files(file_mu_);
    std::shared_ptr<TagIndex> index;
    std::string dir;
    {
        std::lock_guard<std::mutex> lock(mu_);
        index = index_, dir = dir_;
    }
    if (!index) return {};
    const ForgetStats st =
        all ? forget_all_files(*index, dir, DISK_MAGIC, SEG_MAGIC) : forget_tag_files(*index, dir, tag);
    std::lock_guard<std::mutex> lock(mu_);
    for (const std::string& n : st.names)
        std::erase_if(entries_, [&](const OnDisk& d) { return base_name(d.path) == n; });
    return st;
}

}  // namespace tona::server
