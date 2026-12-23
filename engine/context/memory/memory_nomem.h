// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sessions that asked for no memory (#1642): once the marker was seen in a session, the session stays clean for good,
// also when the client replaces its history (the marker is gone from the new first message) and over a restart of the
// server. A session is a hash of tenant, project and session key; the file holds hashes only.
#pragma once

#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <unordered_set>

namespace tona::context {

class NoMemorySessions {
public:
    // `dir`: the folder of the project files; empty keeps the set in memory only.
    explicit NoMemorySessions(const std::filesystem::path& dir);

    bool contains(uint64_t session) const;
    // Adds a session; the oldest ones go beyond the cap. `persist` false keeps it in memory only (memory is off)
    void add(uint64_t session, bool persist);

private:
    void save_locked() const;

    std::filesystem::path file_;
    mutable std::mutex mu_;
    std::deque<uint64_t> order_;
    std::unordered_set<uint64_t> set_;
};

}  // namespace tona::context
