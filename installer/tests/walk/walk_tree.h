// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a step wrote under the sandbox of a walk (its home, with the install root), kept in memory so that the next walk
// in the same state gets the files back by copying them instead of fetching and hashing about 40 MB of release again:
// the first run of the release step in a state is the real one, every later run in the same state replays its lines and
// its files.
#pragma once

#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

namespace tona::walk {

struct TreeEntry {
    std::string path;    // relative to the root
    std::string target;  // symlink target; empty otherwise
    std::string bytes;   // regular file content
    std::filesystem::file_type type = std::filesystem::file_type::none;
    std::filesystem::perms perms = std::filesystem::perms::none;
};

// relative path -> what tells a change: size and time of a file, the target of a link (a step may rewrite a file or
// turn a link without changing its size)
using Listing = std::map<std::string, std::string>;

// Every entry under `root`; empty where the root does not exist yet
inline Listing list_tree(const std::filesystem::path& root) {
    namespace fs = std::filesystem;
    Listing out;
    std::error_code ec;
    if (!fs::exists(root, ec)) return out;
    for (const fs::directory_entry& e : fs::recursive_directory_iterator(root, ec)) {
        const fs::path rel = e.path().lexically_relative(root);
        std::string sign;
        if (e.is_symlink(ec))
            sign = "->" + fs::read_symlink(e.path(), ec).string();
        else if (e.is_regular_file(ec))
            // the file clock counts in __int128 on macOS, for which std::to_string has no overload
            sign = std::to_string(e.file_size(ec)) + "@" +
                   std::to_string(static_cast<long long>(e.last_write_time(ec).time_since_epoch().count()));
        out[rel.string()] = sign;
    }
    return out;
}

// The state a step starts from, as a key part (without the times, which differ between sandboxes)
inline std::string listing_key(const Listing& l) {
    std::string k;
    for (const auto& [path, sign] : l) k += path + ":" + sign.substr(0, sign.find('@')) + ";";
    return k;
}

// The entries `now` has that `before` lacks or holds changed, parents first
inline std::vector<TreeEntry> record_tree(const std::filesystem::path& root, const Listing& before) {
    namespace fs = std::filesystem;
    std::vector<TreeEntry> out;
    for (const auto& [rel, sign] : list_tree(root)) {
        const auto was = before.find(rel);
        if (was != before.end() && was->second == sign) continue;
        const fs::path p = root / rel;
        std::error_code ec;
        TreeEntry e;
        e.path = rel;
        e.type = fs::symlink_status(p, ec).type();
        e.perms = fs::symlink_status(p, ec).permissions();
        if (e.type == fs::file_type::symlink) e.target = fs::read_symlink(p, ec).string();
        if (e.type == fs::file_type::regular) {
            std::ifstream in(p, std::ios::binary);
            e.bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        out.push_back(std::move(e));
    }
    return out;
}

inline void replay_tree(const std::filesystem::path& root, const std::vector<TreeEntry>& tree) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(root, ec);
    for (const TreeEntry& e : tree) {
        const fs::path p = root / e.path;
        if (e.type == fs::file_type::directory) {
            fs::create_directories(p, ec);
        } else if (e.type == fs::file_type::symlink) {
            fs::create_directories(p.parent_path(), ec);
            fs::create_symlink(e.target, p, ec);
        } else {
            fs::create_directories(p.parent_path(), ec);
            std::ofstream(p, std::ios::binary) << e.bytes;
        }
        if (e.type != fs::file_type::symlink) fs::permissions(p, e.perms, ec);
    }
}

}  // namespace tona::walk
