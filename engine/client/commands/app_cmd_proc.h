// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Platform child-process runners and RAII lifecycle guards for `tona app` (included by app_cmd.cpp).
#pragma once

#include "client/commands/app_cmd.h"
#include "client/commands/browser_open.h"

#ifdef _WIN32
#include <windows.h>

// Keep <windows.h> above <shellapi.h> so clang-format does not reorder them
#include <shellapi.h>
#else
#ifdef __linux__
#include <sys/prctl.h>
#endif
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <ostream>
#include <string_view>
#include <thread>

#include "core/sys.h"

namespace tona::client::detail {

namespace fs = std::filesystem;

enum class UrlReadState { Ready, Invalid, Eof };

inline UrlReadState classify_app_line(std::string_view line, std::string& url_out) {
    if (auto parsed = window::parse_sign_in_line(line)) {
        url_out = std::move(*parsed);
        return UrlReadState::Ready;
    }
    if (line.starts_with("Sign in:")) return UrlReadState::Invalid;
    return UrlReadState::Eof;
}

#ifdef _WIN32

inline std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

inline bool open_url_in_browser(const std::string& url) {
    if (!window::is_allowed_loopback_url(url)) return false;
    const std::wstring wurl = utf8_to_wide(url);
    const HINSTANCE res = ShellExecuteW(nullptr, L"open", wurl.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    return reinterpret_cast<intptr_t>(res) > 32;
}

inline int wait_process_win32(HANDLE proc) {
    SetConsoleCtrlHandler(nullptr, TRUE);
    WaitForSingleObject(proc, INFINITE);
    SetConsoleCtrlHandler(nullptr, FALSE);
    DWORD code = 1;
    GetExitCodeProcess(proc, &code);
    return static_cast<int>(code);
}

inline int spawn_app_win32(const fs::path& binary, const std::vector<std::string>& args, std::ostream& err) {
    std::vector<std::string> argv;
    argv.reserve(args.size() + 1);
    argv.push_back(binary.string());
    argv.insert(argv.end(), args.begin(), args.end());
    std::wstring cmdline = utf8_to_wide(install::join_win_cmdline(argv));
    const std::wstring app = binary.wstring();
    STARTUPINFOW si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(app.c_str(), cmdline.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) {
        err << "tona: cannot start " << binary.string() << ": error " << GetLastError() << "\n";
        return 1;
    }
    const int code = wait_process_win32(pi.hProcess);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return code;
}

inline bool read_pipe_line_win32(HANDLE pipe, std::string& line) {
    line.clear();
    char ch = 0;
    DWORD got = 0;
    while (ReadFile(pipe, &ch, 1, &got, nullptr) && got == 1) {
        line.push_back(ch);
        if (ch == '\n') return true;
    }
    return !line.empty();
}

inline UrlReadState wait_sign_in_url_win32(HANDLE read_end, std::string& url_out) {
    std::string line;
    while (read_pipe_line_win32(read_end, line)) {
        const UrlReadState st = classify_app_line(line, url_out);
        if (st == UrlReadState::Ready || st == UrlReadState::Invalid) return st;
        std::fwrite(line.data(), 1, line.size(), stdout);
        std::fflush(stdout);
    }
    return UrlReadState::Eof;
}

struct WinPipes {
    HANDLE stdin_read = nullptr;
    HANDLE stdout_write = nullptr;
};

inline std::wstring build_child_env_win32() {
    std::wstring block;
    if (LPWCH raw = GetEnvironmentStringsW()) {
        for (const wchar_t* p = raw; *p != L'\0'; p += std::wcslen(p) + 1) {
            const std::wstring_view entry(p);
            if (entry.size() >= 27 && _wcsnicmp(entry.data(), L"TONA_PARENT_STDIN_SHUTDOWN=", 27) == 0) continue;
            block.append(entry);
            block.push_back(L'\0');
        }
        FreeEnvironmentStringsW(raw);
    }
    block.append(L"TONA_PARENT_STDIN_SHUTDOWN=1");
    block.push_back(L'\0');
    block.push_back(L'\0');
    return block;
}

inline bool create_piped_process_win32(const fs::path& binary, const std::vector<std::string>& args, WinPipes pipes,
                                       PROCESS_INFORMATION& pi, std::ostream& err) {
    std::vector<std::string> argv{binary.string()};
    argv.insert(argv.end(), args.begin(), args.end());
    std::wstring cmdline = utf8_to_wide(install::join_win_cmdline(argv));
    const std::wstring app = binary.wstring();
    std::wstring env_block = build_child_env_win32();
    STARTUPINFOW si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = pipes.stdin_read;
    si.hStdOutput = pipes.stdout_write;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    if (!CreateProcessW(app.c_str(), cmdline.data(), nullptr, nullptr, TRUE, CREATE_UNICODE_ENVIRONMENT,
                        env_block.data(), nullptr, &si, &pi)) {
        err << "tona: cannot start " << binary.string() << ": error " << GetLastError() << "\n";
        return false;
    }
    return true;
}

// Owns the spawned tona-app child, pipe handles, and drain thread so closing stdin_write signals graceful shutdown
// before falling back to TerminateProcess and joining the drain thread.
struct NativeGuardWin32 {
    PROCESS_INFORMATION pi{};
    HANDLE read_end = nullptr;
    HANDLE stdin_write = nullptr;
    int timeout_ms = 5000;
    std::thread drain;
    bool active = false;

    NativeGuardWin32() = default;
    NativeGuardWin32(const NativeGuardWin32&) = delete;
    NativeGuardWin32& operator=(const NativeGuardWin32&) = delete;

    void start_drain() {
        HANDLE h = read_end;
        read_end = nullptr;
        drain = std::thread([h]() {
            char buf[256];
            DWORD got = 0;
            while (ReadFile(h, buf, sizeof buf, &got, nullptr) && got > 0) {
            }
            CloseHandle(h);
        });
    }

    void stop(DWORD forced_exit_code) {
        if (!active) return;
        if (stdin_write != nullptr) {
            CloseHandle(stdin_write);
            stdin_write = nullptr;
        }
        const DWORD wait_ms = timeout_ms > 0 ? static_cast<DWORD>(timeout_ms) : 0;
        if (WaitForSingleObject(pi.hProcess, wait_ms) != WAIT_OBJECT_0) {
            TerminateProcess(pi.hProcess, forced_exit_code);
            WaitForSingleObject(pi.hProcess, 5000);
        }
        active = false;
    }

    void terminate() { stop(1); }

    ~NativeGuardWin32() {
        terminate();
        if (drain.joinable()) drain.join();
        if (stdin_write != nullptr) CloseHandle(stdin_write);
        if (read_end != nullptr) CloseHandle(read_end);
        if (pi.hThread != nullptr) CloseHandle(pi.hThread);
        if (pi.hProcess != nullptr) CloseHandle(pi.hProcess);
    }
};

inline int handle_window_result_win32(NativeGuardWin32& guard, const std::string& url, window::Result res,
                                      const std::string& reason, const AppRuntime& runtime, std::ostream& err) {
    if (res == window::Result::Unavailable) {
        err << "tona: native window unavailable (" << reason << "); opening in browser\n";
        const bool opened = runtime.open_browser ? runtime.open_browser(url) : open_url_in_browser(url);
        if (!opened) err << "tona: could not open browser; open " << url << "\n";
        const int code = wait_process_win32(guard.pi.hProcess);
        guard.active = false;
        return code;
    }
    if (res == window::Result::Failed) err << "tona: native window failed: " << reason << "\n";
    guard.stop(0);
    return res == window::Result::Closed ? 0 : 1;
}

inline int run_native_win32(const fs::path& binary, const std::vector<std::string>& args, std::ostream& err,
                            const AppRuntime& runtime) {
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE read_end = nullptr;
    HANDLE write_end = nullptr;
    HANDLE stdin_read = nullptr;
    HANDLE stdin_write = nullptr;
    if (!CreatePipe(&read_end, &write_end, &sa, 0)) {
        err << "tona: cannot create pipe: error " << GetLastError() << "\n";
        return 1;
    }
    if (!CreatePipe(&stdin_read, &stdin_write, &sa, 0)) {
        err << "tona: cannot create shutdown pipe: error " << GetLastError() << "\n";
        CloseHandle(read_end);
        CloseHandle(write_end);
        return 1;
    }
    SetHandleInformation(read_end, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(stdin_write, HANDLE_FLAG_INHERIT, 0);
    NativeGuardWin32 guard;
    guard.read_end = read_end;
    guard.stdin_write = stdin_write;
    guard.timeout_ms = runtime.stop_timeout_ms;
    const bool ok = create_piped_process_win32(binary, args, {stdin_read, write_end}, guard.pi, err);
    CloseHandle(write_end);
    CloseHandle(stdin_read);
    if (!ok) return 1;
    guard.active = true;
    std::string url;
    const UrlReadState st = wait_sign_in_url_win32(guard.read_end, url);
    if (st != UrlReadState::Ready) {
        CloseHandle(guard.read_end);
        guard.read_end = nullptr;
        if (st == UrlReadState::Invalid) {
            err << "tona: refused non-loopback sign-in URL from tona-app\n";
            guard.terminate();
            return 1;
        }
        const int code = wait_process_win32(guard.pi.hProcess);
        guard.active = false;
        return code != 0 ? code : 1;
    }
    guard.start_drain();
    window::Spec spec;
    spec.url = url;
    std::string reason;
    const window::Result res = runtime.open_window(spec, reason);
    return handle_window_result_win32(guard, url, res, reason, runtime, err);
}

#else

inline bool open_url_in_browser(const std::string& url) { return open_url_in_browser_posix(url); }

inline int wait_child_posix(pid_t pid, bool ignore_tty_signals) {
    struct sigaction ignore{};
    struct sigaction old_int{};
    struct sigaction old_quit{};
    if (ignore_tty_signals) {
        ignore.sa_handler = SIG_IGN;
        sigaction(SIGINT, &ignore, &old_int);
        sigaction(SIGQUIT, &ignore, &old_quit);
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    if (ignore_tty_signals) {
        sigaction(SIGINT, &old_int, nullptr);
        sigaction(SIGQUIT, &old_quit, nullptr);
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

inline int spawn_app_posix(const fs::path& binary, const std::vector<std::string>& args, std::ostream& err) {
    const std::string bin_str = binary.string();
    std::vector<char*> argv;
    argv.reserve(args.size() + 2);
    argv.push_back(const_cast<char*>(bin_str.c_str()));
    for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    struct sigaction ignore{};
    struct sigaction old_int{};
    struct sigaction old_quit{};
    ignore.sa_handler = SIG_IGN;
    sigaction(SIGINT, &ignore, &old_int);
    sigaction(SIGQUIT, &ignore, &old_quit);
    const pid_t pid = ::fork();
    if (pid == 0) {
        // Restore signals so tona-app handles Ctrl+C and shuts down cleanly as if started directly.
        sigaction(SIGINT, &old_int, nullptr);
        sigaction(SIGQUIT, &old_quit, nullptr);
        ::execv(argv[0], argv.data());
        std::perror(argv[0]);
        ::_exit(127);
    }
    int status = 0;
    if (pid > 0) {
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        }
    }
    sigaction(SIGINT, &old_int, nullptr);
    sigaction(SIGQUIT, &old_quit, nullptr);
    if (pid < 0) {
        err << "tona: cannot start " << bin_str << ": " << std::strerror(errno) << "\n";
        return 1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

inline UrlReadState wait_sign_in_url_posix(FILE* stream, std::string& url_out) {
    char buf[1024];
    while (std::fgets(buf, sizeof buf, stream) != nullptr) {
        const std::string_view line(buf);
        const UrlReadState st = classify_app_line(line, url_out);
        if (st == UrlReadState::Ready || st == UrlReadState::Invalid) return st;
        std::fwrite(line.data(), 1, line.size(), stdout);
        std::fflush(stdout);
    }
    return UrlReadState::Eof;
}

inline pid_t fork_app_piped_posix(const fs::path& binary, const std::vector<std::string>& args, int pipefd[2],
                                  std::ostream& err) {
    const std::string bin_str = binary.string();
    std::vector<char*> argv;
    argv.reserve(args.size() + 2);
    argv.push_back(const_cast<char*>(bin_str.c_str()));
    for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    const pid_t pid = ::fork();
    if (pid == 0) {
#ifdef __linux__
        ::prctl(PR_SET_PDEATHSIG, SIGTERM);
#endif
        for (int* fdp : {&pipefd[0], &pipefd[1]}) {
            if (*fdp >= 0 && *fdp <= STDERR_FILENO) {
                const int nfd = ::fcntl(*fdp, F_DUPFD, STDERR_FILENO + 1);
                if (nfd < 0) ::_exit(127);
                ::close(*fdp);
                *fdp = nfd;
            }
        }
        if (::dup2(pipefd[1], STDOUT_FILENO) < 0) ::_exit(127);
        if (pipefd[0] > STDERR_FILENO) ::close(pipefd[0]);
        if (pipefd[1] > STDERR_FILENO) ::close(pipefd[1]);
        ::execv(argv[0], argv.data());
        std::perror(argv[0]);
        ::_exit(127);
    }
    if (pid < 0) err << "tona: cannot start " << bin_str << ": " << std::strerror(errno) << "\n";
    return pid;
}

inline void terminate_child_posix(pid_t pid, int timeout_ms) {
    ::kill(pid, SIGTERM);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : 0);
    int status = 0;
    while (true) {
        const pid_t got = ::waitpid(pid, &status, WNOHANG);
        if (got == pid || (got < 0 && errno != EINTR)) return;
        if (std::chrono::steady_clock::now() >= deadline) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ::kill(pid, SIGKILL);
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
}

// Owns the spawned tona-app child, pipe stream, and drain thread so any exception terminates the child first (closing
// the pipe write end) and then joins the drain thread cleanly.
struct NativeGuardPosix {
    pid_t pid = -1;
    int timeout_ms = 5000;
    FILE* stream = nullptr;
    std::thread drain;

    NativeGuardPosix(pid_t child, int stop_ms) : pid(child), timeout_ms(stop_ms) {}
    NativeGuardPosix(const NativeGuardPosix&) = delete;
    NativeGuardPosix& operator=(const NativeGuardPosix&) = delete;

    void start_drain() {
        FILE* s = stream;
        stream = nullptr;
        drain = std::thread([s]() {
            char buf[256];
            while (std::fgets(buf, sizeof buf, s) != nullptr) {
            }
            std::fclose(s);
        });
    }

    void terminate() {
        if (pid <= 0) return;
        terminate_child_posix(pid, timeout_ms);
        pid = -1;
    }

    ~NativeGuardPosix() {
        terminate();
        if (drain.joinable()) drain.join();
        if (stream != nullptr) std::fclose(stream);
    }
};

inline int handle_window_result_posix(NativeGuardPosix& guard, const std::string& url, window::Result res,
                                      const std::string& reason, const AppRuntime& runtime, std::ostream& err) {
    if (res == window::Result::Unavailable) {
        err << "tona: native window unavailable (" << reason << "); opening in browser\n";
        if (::isatty(STDOUT_FILENO) != 0) {
            std::printf("Sign in: %s\n", url.c_str());
            std::fflush(stdout);
        }
        const bool opened = runtime.open_browser ? runtime.open_browser(url) : open_url_in_browser(url);
        if (!opened) err << "tona: could not open browser; open " << url << "\n";
        const int code = wait_child_posix(guard.pid, true);
        guard.pid = -1;
        return code;
    }
    if (res == window::Result::Failed) err << "tona: native window failed: " << reason << "\n";
    guard.terminate();
    return res == window::Result::Closed ? 0 : 1;
}

inline int run_native_posix(const fs::path& binary, const std::vector<std::string>& args, std::ostream& err,
                            const AppRuntime& runtime) {
    int pipefd[2] = {-1, -1};
    if (::pipe(pipefd) != 0) {
        err << "tona: cannot create pipe: " << std::strerror(errno) << "\n";
        return 1;
    }
    const pid_t pid = fork_app_piped_posix(binary, args, pipefd, err);
    ::close(pipefd[1]);
    if (pid < 0) {
        ::close(pipefd[0]);
        return 1;
    }
    NativeGuardPosix guard(pid, runtime.stop_timeout_ms);
    guard.stream = ::fdopen(pipefd[0], "r");
    if (guard.stream == nullptr) {
        ::close(pipefd[0]);
        return 1;
    }
    std::string url;
    const UrlReadState st = wait_sign_in_url_posix(guard.stream, url);
    if (st != UrlReadState::Ready) {
        std::fclose(guard.stream);
        guard.stream = nullptr;
        if (st == UrlReadState::Invalid) {
            err << "tona: refused non-loopback sign-in URL from tona-app\n";
            return 1;
        }
        const int code = wait_child_posix(guard.pid, false);
        guard.pid = -1;
        return code != 0 ? code : 1;
    }
    // Drain stdout on a helper thread so tona-app never receives SIGPIPE while the window is open.
    guard.start_drain();
    window::Spec spec;
    spec.url = url;
    std::string reason;
    const window::Result res = runtime.open_window(spec, reason);
    return handle_window_result_posix(guard, url, res, reason, runtime, err);
}

#endif

}  // namespace tona::client::detail
