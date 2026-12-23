// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Cross-platform zero-shell subprocess runner for invoking the sandboxed `tona-parse` binary
// with PDF bytes on stdin and bounded JSON capture on stdout (included by ocr_cmd.cpp).
#pragma once

#ifndef _WIN32
#ifdef __linux__
#include <sys/prctl.h>
#endif
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "core/sys.h"

namespace tona::client::detail {

namespace fs = std::filesystem;

inline constexpr size_t kMaxParseOutputBytes = 4ULL << 20;  // 4 MiB JSON cap (matches parseclient::maxRenderOutput)
inline constexpr size_t kMaxParseStderrBytes = 4096;        // 4 KiB stderr diagnostic cap
inline constexpr int kParseExitSandbox = 3;                 // tona-parse exitSandbox code
// STATUS_DLL_INIT_FAILED: a library of the confined reader (pdfium.dll needs user32) cannot start where no desktop
// session exists, for example over ssh or in a service.
inline constexpr unsigned kWinDllInitFailed = 0xC0000142u;
inline constexpr int kParseWallTimeoutMs = 75000;  // 75 s parent backstop (tona-parse watchdog is 60 s)

// What to tell the user when tona-parse ended with `code` and wrote nothing to stderr.
inline std::string describe_silent_parse_exit(int code) {
    if (static_cast<unsigned>(code) == kWinDllInitFailed) {
        return "exit code 0xC0000142: reading PDF files on Windows needs a signed-in desktop session; run it there";
    }
    return "exit code " + std::to_string(code);
}

struct ParseProcResult {
    int exit_code = -1;
    bool output_overflow = false;
    bool timed_out = false;
    std::string stdout_data;
    std::string stderr_data;
};

// Build a minimal double-NUL-terminated UTF-16 Windows environment block containing only SYSTEMROOT (if set) and
// LOCALAPPDATA (if given), so Windows DLL loading works without inheriting parent tokens, secrets, or user paths.
// CreateProcessW with an AppContainer fails with ERROR_ENVVAR_NOT_FOUND (203) when the block has no LOCALAPPDATA:
// Windows rewrites that variable (and TEMP, TMP) to the container's own folders and needs it to do so. The child sees
// the container folder, never this value (app/internal/parseclient/proc_windows.go does the same).
inline std::wstring build_minimal_win_env_block(const std::wstring& sysroot, const std::wstring& local_app_data = {}) {
    std::wstring block;
    const auto add = [&block](const wchar_t* name, const std::wstring& value) {
        if (value.empty() || value.contains(L'\0')) return;
        block += name;
        block += value;
        block.push_back(L'\0');
    };
    add(L"SYSTEMROOT=", sysroot);
    add(L"LOCALAPPDATA=", local_app_data);
    block.push_back(L'\0');
    if (block.size() == 1) block.push_back(L'\0');
    return block;
}

}  // namespace tona::client::detail

#ifdef _WIN32
#include "client/commands/ocr_parse_proc_win.h"
#else

namespace tona::client::detail {

inline void close_pipe_pair(int p[2]) {
    if (p[0] >= 0) ::close(p[0]), p[0] = -1;
    if (p[1] >= 0) ::close(p[1]), p[1] = -1;
}

inline void write_all_posix(int fd, const std::string& data) {
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::write(fd, data.data() + off, data.size() - off);
        if (n > 0) {
            off += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    ::close(fd);
}

inline void read_capped_posix(int fd, size_t limit, int timeout_ms, std::string& out, bool& overflow, bool& timed_out) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    char buf[8192];
    while (true) {
        const auto rem =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        if (rem <= 0) {
            timed_out = true;
            break;
        }
        struct pollfd pfd{fd, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, static_cast<int>(rem));
        if (pr < 0 && errno == EINTR) continue;
        if (pr == 0) {
            timed_out = true;
            break;
        }
        if (pr < 0) break;
        const ssize_t n = ::read(fd, buf, sizeof buf);
        if (n > 0) {
            if (out.size() + static_cast<size_t>(n) > limit) {
                overflow = true;
                break;
            }
            out.append(buf, static_cast<size_t>(n));
        } else if (n == 0 || (n < 0 && errno != EINTR)) {
            break;
        }
    }
    ::close(fd);
}

inline pid_t fork_parse_posix(const fs::path& binary, const std::vector<std::string>& args, int in_p[2], int out_p[2],
                              int err_p[2], std::string& err) {
    const std::string bin_str = binary.string();
    std::vector<char*> argv;
    argv.reserve(args.size() + 2);
    argv.push_back(const_cast<char*>(bin_str.c_str()));
    for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    char* empty_env[] = {nullptr};
    const pid_t pid = ::fork();
    if (pid == 0) {
#ifdef __linux__
        ::prctl(PR_SET_PDEATHSIG, SIGKILL);
#endif
        // Relocate any pipe fd that landed on 0/1/2 so dup2 cannot clobber another pipe fd.
        auto lift_fd = [](int& fd) {
            if (fd >= 0 && fd <= STDERR_FILENO) {
                const int nfd = ::fcntl(fd, F_DUPFD, STDERR_FILENO + 1);
                if (nfd < 0) ::_exit(127);
                ::close(fd);
                fd = nfd;
            }
        };
        for (int* fdp : {&in_p[0], &in_p[1], &out_p[0], &out_p[1], &err_p[0], &err_p[1]}) lift_fd(*fdp);
        if (::dup2(in_p[0], STDIN_FILENO) < 0 || ::dup2(out_p[1], STDOUT_FILENO) < 0 ||
            ::dup2(err_p[1], STDERR_FILENO) < 0)
            ::_exit(127);
        for (int fd : {in_p[0], in_p[1], out_p[0], out_p[1], err_p[0], err_p[1]}) {
            if (fd > STDERR_FILENO) ::close(fd);
        }
        ::execve(argv[0], argv.data(), empty_env);
        ::_exit(127);
    }
    if (pid < 0) err = "cannot start tona-parse: " + std::string(std::strerror(errno));
    return pid;
}

inline int reap_parse_posix(pid_t pid, bool force_kill, int timeout_ms, bool& timed_out) {
    if (force_kill) ::kill(pid, SIGKILL);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    int status = 0;
    while (true) {
        const pid_t got = ::waitpid(pid, &status, force_kill ? 0 : WNOHANG);
        if (got == pid) break;
        if (got < 0 && errno != EINTR) return -1;
        if (std::chrono::steady_clock::now() >= deadline) {
            timed_out = true;
            ::kill(pid, SIGKILL);
            while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
            }
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

inline bool run_parse_proc(const fs::path& binary, const std::vector<std::string>& args, const std::string& stdin_data,
                           ParseProcResult& res, std::string& err) {
    int in_p[2] = {-1, -1}, out_p[2] = {-1, -1}, err_p[2] = {-1, -1};
    if (::pipe(in_p) != 0 || ::pipe(out_p) != 0 || ::pipe(err_p) != 0) {
        close_pipe_pair(in_p);
        close_pipe_pair(out_p);
        close_pipe_pair(err_p);
        err = "cannot create pipes for tona-parse: " + std::string(std::strerror(errno));
        return false;
    }
    struct sigaction ignore{};
    struct sigaction old_pipe{};
    ignore.sa_handler = SIG_IGN;
    sigaction(SIGPIPE, &ignore, &old_pipe);
    const pid_t pid = fork_parse_posix(binary, args, in_p, out_p, err_p, err);
    ::close(in_p[0]);
    ::close(out_p[1]);
    ::close(err_p[1]);
    if (pid < 0) {
        ::close(in_p[1]);
        ::close(out_p[0]);
        ::close(err_p[0]);
        sigaction(SIGPIPE, &old_pipe, nullptr);
        return false;
    }
    bool err_overflow = false;
    bool err_timeout = false;
    std::thread writer([fd = in_p[1], &stdin_data]() { write_all_posix(fd, stdin_data); });
    std::thread err_reader([fd = err_p[0], &res, &err_overflow, &err_timeout]() {
        read_capped_posix(fd, kMaxParseStderrBytes, kParseWallTimeoutMs, res.stderr_data, err_overflow, err_timeout);
    });
    read_capped_posix(out_p[0], kMaxParseOutputBytes, kParseWallTimeoutMs, res.stdout_data, res.output_overflow,
                      res.timed_out);
    const bool kill_now = res.output_overflow || res.timed_out;
    res.exit_code = reap_parse_posix(pid, kill_now, 5000, res.timed_out);
    writer.join();
    err_reader.join();
    sigaction(SIGPIPE, &old_pipe, nullptr);
    return true;
}

}  // namespace tona::client::detail

#endif
