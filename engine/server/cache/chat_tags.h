// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Who a stored conversation belongs to, so that deleting a chat removes what the cache kept of it.
//
// A request carries the names of its chat (X-Tona-Session, X-Tona-Chat); the engine keeps only their hashes, the tags.
// A tag set marks a stash entry, a slot's conversation, and in the folder index (tags.idx, mode 0600) every file that
// holds the text of a chat. kUnnamedTag marks a file that holds text of a request that named no chat (a raw API client
// without X-Tona-Chat or X-Tona-Session): forgetting a chat never removes it, "forget all" does. A cache file the index
// does not know (from before the index, or after the index was lost or cut) is deleted when the cache starts
// (sweep_unknown in forget_files.h), because it may hold a whole conversation that no chat could be deleted from.
#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "server/cache/new_file.h"

namespace tona::server {

using Tags = std::vector<uint64_t>;  // sorted, unique
constexpr uint64_t kUnnamedTag = 0;

// 64-bit FNV-1a of the name under a domain prefix; never 0 and never the name itself
inline uint64_t chat_tag(std::string_view name) {
    uint64_t h = 1469598103934665603ull;
    for (const char c : std::string("tona-forget:") + std::string(name))
        h = (h ^ static_cast<uint8_t>(c)) * 1099511628211ull;
    return h == kUnnamedTag ? 1 : h;
}

inline void merge_tags(Tags& into, const Tags& from) {
    into.insert(into.end(), from.begin(), from.end());
    std::sort(into.begin(), into.end());
    into.erase(std::unique(into.begin(), into.end()), into.end());
}

// What a request marks: its chat tags and whether the cache may keep it (tona_store)
struct ChatMark {
    Tags tags;  // empty: the request named no chat (kUnnamedTag in the index)
    bool nostore = false;
};

// The files of one cache folder and the chats they hold. Thread safe.
class TagIndex {
public:
    explicit TagIndex(std::string dir) : dir_(std::move(dir)) { load(); }

    // The tags of a file that was written or restored for a request: an empty set marks it unnamed
    void add(const std::string& name, const Tags& tags) {
        std::lock_guard<std::mutex> lk(mu_);
        Tags& have = files_[name];
        const size_t before = have.size();
        merge_tags(have, tags.empty() ? Tags{kUnnamedTag} : tags);
        if (have.size() != before || before == 0) save();
    }
    // A chat is gone: its tag leaves every file, and the files that no chat and nothing permanent holds are returned
    std::vector<std::string> release(uint64_t tag) {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::string> gone;
        for (auto it = files_.begin(); it != files_.end();) {
            const auto pos = std::find(it->second.begin(), it->second.end(), tag);
            if (pos != it->second.end()) it->second.erase(pos);
            if (it->second.empty()) {
                gone.push_back(it->first);
                it = files_.erase(it);
            } else {
                ++it;
            }
        }
        if (!gone.empty()) save();
        return gone;
    }
    void forget_name(const std::string& name) {
        std::lock_guard<std::mutex> lk(mu_);
        if (files_.erase(name) != 0) save();
    }
    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        files_.clear();
        save();
    }
    // Is the file known (it has an entry)? A file that was forgotten while its write was queued has none
    bool knows(const std::string& name) {
        std::lock_guard<std::mutex> lk(mu_);
        return files_.contains(name);
    }
    Tags tags_of(const std::string& name) {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = files_.find(name);
        return it == files_.end() ? Tags{} : it->second;
    }

private:
    std::string path() const { return (std::filesystem::path(dir_) / "tags.idx").string(); }
    void load() {
        std::ifstream in(path());
        std::string line;
        // A last line without its newline was cut (a copy or a full disk): its file is unknown and swept at the start
        while (std::getline(in, line)) {
            if (in.eof()) break;
            std::istringstream ls(line);
            std::string name;
            ls >> name;
            Tags t;
            bool ok = true;
            for (std::string w; ls >> w;) {
                try {
                    t.push_back(std::stoull(w, nullptr, 16));
                } catch (const std::exception&) {
                    ok = false;
                }
            }
            if (!ok) continue;
            std::error_code ec;
            if (!name.empty() && !t.empty() && std::filesystem::exists(std::filesystem::path(dir_) / name, ec))
                files_[name] = t;  // an entry of a file that is gone is dropped here
        }
    }
    // With mu_ held. Written whole to a new name and renamed, so a crash leaves the old index
    void save() const {
        const std::string tmp = path() + ".tmp";
        bool ok = false;
        {
            NewFile out(tmp);
            for (const auto& [name, tags] : files_) {
                std::ostringstream ls;
                ls << name << std::hex;
                for (const uint64_t t : tags) ls << ' ' << t;
                ls << '\n';
                out.put(ls.str().data(), ls.str().size());
            }
            ok = out.ok();
        }
        std::error_code ec;
        if (!ok) {
            std::filesystem::remove(tmp, ec);
            return;
        }
        std::filesystem::rename(tmp, path(), ec);
    }

    std::string dir_;
    std::mutex mu_;
    std::map<std::string, Tags> files_;
};

// One index per folder for the whole process (several models share a folder)
inline std::shared_ptr<TagIndex> tag_index(const std::string& dir) {
    static std::mutex mu;
    static std::map<std::string, std::weak_ptr<TagIndex>> all;
    std::lock_guard<std::mutex> lk(mu);
    if (auto live = all[dir].lock()) return live;
    auto fresh = std::make_shared<TagIndex>(dir);
    all[dir] = fresh;
    return fresh;
}

}  // namespace tona::server
