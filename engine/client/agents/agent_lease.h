// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Active coding-agent lease files under <state_dir>/active-agents/<pid> so closing `tona app` does not stop
// `tona-server` while a coding agent (`tona claude`, `opencode`, `junie`, `pi`) is running.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace tona::client {

// Parse a strictly positive decimal PID filename (rejects signs, leading zeros, non-digits, and overflow).
std::optional<int64_t> parse_lease_pid(std::string_view name);

// True when the OS reports process `pid` as alive (or alive with EPERM / ERROR_ACCESS_DENIED).
bool is_lease_pid_alive(int64_t pid);

// RAII marker written at `<state_dir>/active-agents/<pid>` for the lifetime of a launched coding agent.
class AgentLease {
public:
    explicit AgentLease(const std::string& state_dir);
    ~AgentLease();

    AgentLease(const AgentLease&) = delete;
    AgentLease& operator=(const AgentLease&) = delete;
    AgentLease(AgentLease&& other) noexcept;
    AgentLease& operator=(AgentLease&& other) noexcept;

    bool active() const { return !path_.empty(); }
    const std::filesystem::path& path() const { return path_; }

private:
    void release();
    std::filesystem::path path_;
};

// Scan `<state_dir>/active-agents/`, prune stale dead-PID markers, and return true if any live coding agent exists.
bool has_live_coding_agent(const std::string& state_dir);

}  // namespace tona::client
