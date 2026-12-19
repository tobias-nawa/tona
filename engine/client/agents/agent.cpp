// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/agents/agent.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#endif

#include <algorithm>
#include <filesystem>

namespace fs = std::filesystem;

namespace tona::client {

namespace {

bool write_temp_private(const fs::path& tmp, const std::string& content) {
#ifdef _WIN32
    DeleteFileW(tmp.c_str());
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    size_t written = 0;
    bool ok = true;
    while (written < content.size()) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(content.size() - written, 0x7fffffffU));
        DWORD n = 0;
        if (!WriteFile(h, content.data() + written, chunk, &n, nullptr) || n == 0) {
            ok = false;
            break;
        }
        written += n;
    }
    CloseHandle(h);
    if (!ok) DeleteFileW(tmp.c_str());
    return ok;
#else
    (void)::unlink(tmp.c_str());
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, static_cast<mode_t>(0600));
    if (fd < 0) return false;
    (void)::fchmod(fd, static_cast<mode_t>(0600));
    size_t written = 0;
    bool ok = true;
    while (written < content.size()) {
        const ssize_t n = ::write(fd, content.data() + written, content.size() - written);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            ok = false;
            break;
        }
        written += static_cast<size_t>(n);
    }
    if (::close(fd) != 0) ok = false;
    if (!ok) (void)::unlink(tmp.c_str());
    return ok;
#endif
}

}  // namespace

std::string agent_usage(const std::string& agent) {
    return "usage: tona " + agent + " [folder] [" + agent + " options]\nRuns " + agent +
           " in the folder (default: here) against the local server, starting the server first if none runs.\n"
           "Options after the folder go to " +
           agent + " as they are.\nExample: tona " + agent + " ~/project\n";
}

bool is_agent(const std::string& word) {
    return word == "claude" || word == "opencode" || word == "junie" || word == "pi";
}

std::string agent_command(const std::string& agent, const AgentContext& c, const std::vector<std::string>& user_args,
                          AgentCommand& out) {
    if (agent == "claude") return claude_command(c, user_args, out);
    if (agent == "opencode") return opencode_command(c, user_args, out);
    if (agent == "junie") return junie_command(c, user_args, out);
    if (agent == "pi") return pi_command(c, user_args, out);
    return "unknown agent: " + agent;
}

std::string hint_text(int port) {
    const std::string p = std::to_string(port);
    return "The language model you are talking to is served by tona-server on 127.0.0.1:" + p +
           " on this machine. Never stop, kill or restart that process (shown as tona-server), and do not bind your "
           "own apps or tests to port " +
           p + "; pick another port for them.";
}

bool has_arg_with_prefix(const std::vector<std::string>& args, const std::string& prefix) {
    for (const std::string& a : args)
        if (a.starts_with(prefix)) return true;
    return false;
}

std::string write_file_atomic(const std::string& path, const std::string& content) {
    std::error_code ec;
    const fs::path target(path);
    fs::create_directories(target.parent_path(), ec);
    if (ec) return target.parent_path().string() + ": " + ec.message();
    // The pid in the name: two tona invocations never write the same temporary file
#ifdef _WIN32
    const auto pid = _getpid();
#else
    const auto pid = ::getpid();
#endif
    const fs::path tmp = target.string() + "." + std::to_string(pid) + ".tmp";
    if (!write_temp_private(tmp, content)) return tmp.string() + ": cannot write";
    fs::rename(tmp, target, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return path + ": cannot replace";
    }
    return {};
}

}  // namespace tona::client
