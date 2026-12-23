// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Removing the files of the prompt-cache folder that belong to a deleted chat, or all of ours (#1644).
#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "server/cache/chat_tags.h"

namespace tona::server {

struct ForgetStats {
    size_t files = 0, failed = 0;
    uint64_t bytes = 0;
    std::vector<std::string> names;  // what was removed
};

// A file that is ours by name and, for the two big kinds, by its first four bytes (the magic of .bin and .seg)
inline bool is_cache_file(const std::filesystem::path& p, uint32_t bin_magic, uint32_t seg_magic) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec) || std::filesystem::is_symlink(p, ec)) return false;
    const std::string ext = p.extension().string(), name = p.filename().string();
    if (ext == ".tmp" || ext == ".park") return name.size() > 17 && (name[16] == '-' || name.starts_with("park-"));
    if (ext != ".bin" && ext != ".seg") return false;
    uint32_t magic = 0;
    std::ifstream in(p, std::ios::binary);
    in.read(reinterpret_cast<char*>(&magic), sizeof magic);
    return in && magic == (ext == ".bin" ? bin_magic : seg_magic);
}

inline void remove_one(const std::filesystem::path& p, ForgetStats& st) {
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(p, ec);
    if (ec) return;  // already gone
    if (std::filesystem::remove(p, ec) && !ec)
        st.files++, st.bytes += size, st.names.push_back(p.filename().string());
    else
        st.failed++;
}

// The files that no chat holds any more after `tag` left them
inline ForgetStats forget_tag_files(TagIndex& index, const std::string& dir, uint64_t tag) {
    ForgetStats st;
    for (const std::string& name : index.release(tag)) remove_one(std::filesystem::path(dir) / name, st);
    return st;
}

// At the start of the cache: the .bin and .seg files of ours that the index has no entry for. They may hold whole
// conversations that no chat could be deleted from (files from before the index, an index that was lost or cut), and a
// cache costs one prefill at most. The index learns a file before the file is written, so a running writer's files are
// known.
inline ForgetStats sweep_unknown(TagIndex& index, const std::string& dir, uint32_t bin_magic, uint32_t seg_magic) {
    ForgetStats st;
    std::error_code ec;
    for (const auto& f : std::filesystem::directory_iterator(dir, ec)) {
        const std::string ext = f.path().extension().string();
        if ((ext == ".bin" || ext == ".seg") && !index.knows(f.path().filename().string()) &&
            is_cache_file(f.path(), bin_magic, seg_magic))
            remove_one(f.path(), st);
    }
    return st;
}

// Every cache file of ours in the folder, whatever model wrote it, with leftovers of writes and the index
inline ForgetStats forget_all_files(TagIndex& index, const std::string& dir, uint32_t bin_magic, uint32_t seg_magic) {
    ForgetStats st;
    std::error_code ec;
    for (const auto& f : std::filesystem::directory_iterator(dir, ec))
        if (is_cache_file(f.path(), bin_magic, seg_magic)) remove_one(f.path(), st);
    index.clear();
    return st;
}

}  // namespace tona::server
