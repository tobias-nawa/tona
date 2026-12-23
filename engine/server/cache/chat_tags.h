// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Who a stored conversation belongs to, so that deleting a chat removes what the cache kept of it.
//
// A request carries the names of its chat (X-Tona-Session, X-Tona-Chat); the engine keeps only their hashes, the tags.
// A tag set marks a stash entry, a slot's conversation, and in the folder index (tags.idx, mode 0600) every file that
// holds the text of a chat. kPermanent marks what holds no chat text (a warm-up of the system part, a file from before
// the index): forgetting a chat never removes it.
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
constexpr uint64_t kPermanentTag = 0;

// 64-bit FNV-1a of the name under a domain prefix; never 0 and never the name itself
inline uint64_t chat_tag(std::string_view name) {
    uint64_t h = 1469598103934665603ull;
    for (const char c : std::string("tona-forget:") + std::string(name))
        h = (h ^ static_cast<uint8_t>(c)) * 1099511628211ull;
    return h == kPermanentTag ? 1 : h;
}

inline void merge_tags(Tags& into, const Tags& from) {
    into.insert(into.end(), from.begin(), from.end());
    std::sort(into.begin(), into.end());
    into.erase(std::unique(into.begin(), into.end()), into.end());
}

// What a request marks: its chat tags and whether the cache may keep it (tona_store)
struct ChatMark {
    Tags tags;  // empty: holds no chat text (kPermanentTag in the index)
    bool nostore = false;
};

// The files of one cache folder and the chats they hold. Thread safe.
class TagIndex {
public:
    explicit TagIndex(std::string dir) : dir_(std::move(dir)) { load(); }

    // The tags of a file that was written or restored for a request: an empty set marks it permanent
    void add(const std::string& name, const Tags& tags) {
        std::lock_guard<std::mutex> lk(mu_);
        Tags& have = files_[name];
        const size_t before = have.size();
        merge_tags(have, tags.empty() ? Tags{kPermanentTag} : tags);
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
        while (std::getline(in, line)) {
            std::istringstream ls(line);
            std::string name;
            ls >> name;
            Tags t;
            for (std::string w; ls >> w;) t.push_back(std::stoull(w, nullptr, 16));
            std::error_code ec;
            if (!name.empty() && !t.empty() && std::filesystem::exists(std::filesystem::path(dir_) / name, ec))
                files_[name] = t;  // an entry of a file that is gone is dropped here
        }
    }
    // With mu_ held. Written whole to a new name and renamed, so a crash leaves the old index
    void save() const {
        const std::string tmp = path() + ".tmp";
        {
            NewFile out(tmp);
            for (const auto& [name, tags] : files_) {
                std::ostringstream ls;
                ls << name << std::hex;
                for (const uint64_t t : tags) ls << ' ' << t;
                ls << '\n';
                out.put(ls.str().data(), ls.str().size());
            }
        }
        std::error_code ec;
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
