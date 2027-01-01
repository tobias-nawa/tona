// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Active coding-agent PID lease files under <state_dir>/active-agents/<pid>.
#include "client/agents/agent_lease.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <climits>
#include <csignal>
#include <fstream>
#include <limits>
#include <utility>

namespace fs = std::filesystem;

namespace tona::client {

namespace {

int64_t current_pid() {
#ifdef _WIN32
    return static_cast<int64_t>(GetCurrentProcessId());
#else
    return static_cast<int64_t>(::getpid());
#endif
}

fs::path lease_dir(const std::string& state_dir) { return fs::path(state_dir) / "active-agents"; }

bool create_marker_file(const fs::path& dir, const fs::path& file) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) return false;
#ifdef _WIN32
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    return static_cast<bool>(out);
#else
    (void)::chmod(dir.string().c_str(), 0700);
    const int fd = ::open(file.string().c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
    if (fd < 0) return false;
    ::close(fd);
    return true;
#endif
}

}  // namespace

std::optional<int64_t> parse_lease_pid(std::string_view name) {
    if (name.empty() || name.front() == '0' || name.size() > 10) return std::nullopt;
    int64_t value = 0;
    for (const char ch : name) {
        if (ch < '0' || ch > '9') return std::nullopt;
        value = value * 10 + (ch - '0');
        if (value > static_cast<int64_t>(std::numeric_limits<int>::max())) return std::nullopt;
    }
    return value > 0 ? std::optional<int64_t>(value) : std::nullopt;
}

bool is_lease_pid_alive(int64_t pid) {
    if (pid <= 0 || pid > static_cast<int64_t>(std::numeric_limits<int>::max())) return false;
#ifdef _WIN32
    HANDLE proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (proc == nullptr) return GetLastError() == ERROR_ACCESS_DENIED;
    DWORD exit_code = 0;
    const BOOL ok = GetExitCodeProcess(proc, &exit_code);
    CloseHandle(proc);
    return ok != FALSE && exit_code == STILL_ACTIVE;
#else
    if (::kill(static_cast<pid_t>(pid), 0) == 0) return true;
    return errno == EPERM;
#endif
}

AgentLease::AgentLease(const std::string& state_dir) {
    if (state_dir.empty()) return;
    const int64_t pid = current_pid();
    if (pid <= 0) return;
    const fs::path dir = lease_dir(state_dir);
    const fs::path file = dir / std::to_string(pid);
    if (create_marker_file(dir, file)) path_ = file;
}

AgentLease::~AgentLease() { release(); }

AgentLease::AgentLease(AgentLease&& other) noexcept : path_(std::exchange(other.path_, {})) {}

AgentLease& AgentLease::operator=(AgentLease&& other) noexcept {
    if (this != &other) {
        release();
        path_ = std::exchange(other.path_, {});
    }
    return *this;
}

void AgentLease::release() {
    if (path_.empty()) return;
    std::error_code ec;
    fs::remove(path_, ec);
    path_.clear();
}

bool has_live_coding_agent(const std::string& state_dir) {
    if (state_dir.empty()) return false;
    std::error_code ec;
    const fs::path dir = lease_dir(state_dir);
    if (!fs::is_directory(dir, ec)) return false;
    bool live = false;
    for (const fs::directory_entry& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        std::error_code type_ec;
        if (!entry.is_regular_file(type_ec) || type_ec) continue;
        const std::string name = entry.path().filename().string();
        const std::optional<int64_t> pid = parse_lease_pid(name);
        if (!pid) continue;
        if (is_lease_pid_alive(*pid)) {
            live = true;
        } else {
            std::error_code rm_ec;
            fs::remove(entry.path(), rm_ec);
        }
    }
    return live;
}

}  // namespace tona::client
