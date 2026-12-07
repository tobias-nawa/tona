// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/app_cmd.h"

#ifdef _WIN32
#include <windows.h>

// Keep <windows.h> above <shellapi.h> so clang-format does not reorder them
#include <shellapi.h>
#else
#ifdef __linux__
#include <sys/prctl.h>
#endif
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ostream>
#include <string_view>
#include <thread>

#include "core/sys.h"

namespace fs = std::filesystem;

namespace tona::client {

namespace {

bool is_open_flag(std::string_view arg) {
    return arg == "--open" || arg == "-open" || arg.starts_with("--open=") || arg.starts_with("-open=");
}

bool is_no_open_flag(std::string_view arg) { return arg == "--no-open" || arg == "-no-open"; }

bool is_browser_flag(std::string_view arg) { return arg == "--browser" || arg == "-browser"; }

bool is_print_url_flag(std::string_view arg) {
    return arg == "--print-url" || arg == "-print-url" || arg.starts_with("--print-url=") ||
           arg.starts_with("-print-url=");
}

enum class UrlReadState { Ready, Invalid, Eof };

UrlReadState classify_app_line(std::string_view line, std::string& url_out) {
    if (auto parsed = window::parse_sign_in_line(line)) {
        url_out = std::move(*parsed);
        return UrlReadState::Ready;
    }
    if (line.starts_with("Sign in:")) return UrlReadState::Invalid;
    return UrlReadState::Eof;
}

#ifdef _WIN32

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

bool open_url_in_browser(const std::string& url) {
    if (!window::is_allowed_loopback_url(url)) return false;
    const std::wstring wurl = utf8_to_wide(url);
    const HINSTANCE res = ShellExecuteW(nullptr, L"open", wurl.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    return reinterpret_cast<intptr_t>(res) > 32;
}

int wait_process_win32(HANDLE proc) {
    SetConsoleCtrlHandler(nullptr, TRUE);
    WaitForSingleObject(proc, INFINITE);
    SetConsoleCtrlHandler(nullptr, FALSE);
    DWORD code = 1;
    GetExitCodeProcess(proc, &code);
    return static_cast<int>(code);
}

int spawn_app_win32(const fs::path& binary, const std::vector<std::string>& args, std::ostream& err) {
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

bool read_pipe_line_win32(HANDLE pipe, std::string& line) {
    line.clear();
    char ch = 0;
    DWORD got = 0;
    while (ReadFile(pipe, &ch, 1, &got, nullptr) && got == 1) {
        line.push_back(ch);
        if (ch == '\n') return true;
    }
    return !line.empty();
}

UrlReadState wait_sign_in_url_win32(HANDLE read_end, std::string& url_out) {
    std::string line;
    while (read_pipe_line_win32(read_end, line)) {
        const UrlReadState st = classify_app_line(line, url_out);
        if (st == UrlReadState::Ready || st == UrlReadState::Invalid) return st;
        std::fwrite(line.data(), 1, line.size(), stdout);
        std::fflush(stdout);
    }
    return UrlReadState::Eof;
}

bool create_piped_process_win32(const fs::path& binary, const std::vector<std::string>& args, HANDLE write_end,
                                PROCESS_INFORMATION& pi, std::ostream& err) {
    std::vector<std::string> argv{binary.string()};
    argv.insert(argv.end(), args.begin(), args.end());
    std::wstring cmdline = utf8_to_wide(install::join_win_cmdline(argv));
    const std::wstring app = binary.wstring();
    STARTUPINFOW si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = write_end;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    if (!CreateProcessW(app.c_str(), cmdline.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) {
        err << "tona: cannot start " << binary.string() << ": error " << GetLastError() << "\n";
        return false;
    }
    return true;
}

int handle_window_result_win32(HANDLE proc, const std::string& url, window::Result res, const std::string& reason,
                               const AppRuntime& runtime, std::ostream& err) {
    if (res == window::Result::Unavailable) {
        err << "tona: native window unavailable (" << reason << "); opening in browser\n";
        const bool opened = runtime.open_browser ? runtime.open_browser(url) : open_url_in_browser(url);
        if (!opened) err << "tona: could not open browser; open " << url << "\n";
        return wait_process_win32(proc);
    }
    if (res == window::Result::Failed) err << "tona: native window failed: " << reason << "\n";
    TerminateProcess(proc, 0);
    WaitForSingleObject(proc, 5000);
    return res == window::Result::Closed ? 0 : 1;
}

int run_native_win32(const fs::path& binary, const std::vector<std::string>& args, std::ostream& err,
                     const AppRuntime& runtime) {
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE read_end = nullptr;
    HANDLE write_end = nullptr;
    if (!CreatePipe(&read_end, &write_end, &sa, 0)) {
        err << "tona: cannot create pipe: error " << GetLastError() << "\n";
        return 1;
    }
    SetHandleInformation(read_end, HANDLE_FLAG_INHERIT, 0);
    PROCESS_INFORMATION pi{};
    const bool ok = create_piped_process_win32(binary, args, write_end, pi, err);
    CloseHandle(write_end);
    if (!ok) {
        CloseHandle(read_end);
        return 1;
    }
    std::string url;
    const UrlReadState st = wait_sign_in_url_win32(read_end, url);
    if (st != UrlReadState::Ready) {
        if (st == UrlReadState::Invalid) {
            err << "tona: refused non-loopback sign-in URL from tona-app\n";
            TerminateProcess(pi.hProcess, 1);
        }
        CloseHandle(read_end);
        const int code = wait_process_win32(pi.hProcess);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return st == UrlReadState::Invalid ? 1 : (code != 0 ? code : 1);
    }
    std::thread drain([read_end]() {
        char buf[256];
        DWORD got = 0;
        while (ReadFile(read_end, buf, sizeof buf, &got, nullptr) && got > 0) {
        }
        CloseHandle(read_end);
    });
    window::Spec spec;
    spec.url = url;
    std::string reason;
    const window::Result res = runtime.open_window(spec, reason);
    const int exit_code = handle_window_result_win32(pi.hProcess, url, res, reason, runtime, err);
    drain.join();
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return exit_code;
}

#else

bool open_url_in_browser(const std::string& url) {
    if (!window::is_allowed_loopback_url(url)) return false;
#if defined(__APPLE__)
    const char* opener = "open";
#else
    const char* opener = "xdg-open";
#endif
    const pid_t child = ::fork();
    if (child < 0) return false;
    if (child == 0) {
        // Double-fork so the desktop opener is reparented to init and never blocks or leaves a zombie.
        const pid_t grand = ::fork();
        if (grand == 0) {
            ::execlp(opener, opener, url.c_str(), nullptr);
            ::_exit(127);
        }
        ::_exit(grand < 0 ? 1 : 0);
    }
    int status = 0;
    while (::waitpid(child, &status, 0) < 0 && errno == EINTR) {
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

int wait_child_posix(pid_t pid, bool ignore_tty_signals) {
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

int spawn_app_posix(const fs::path& binary, const std::vector<std::string>& args, std::ostream& err) {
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

UrlReadState wait_sign_in_url_posix(FILE* stream, std::string& url_out) {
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

pid_t fork_app_piped_posix(const fs::path& binary, const std::vector<std::string>& args, int pipefd[2],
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
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        ::execv(argv[0], argv.data());
        std::perror(argv[0]);
        ::_exit(127);
    }
    if (pid < 0) err << "tona: cannot start " << bin_str << ": " << std::strerror(errno) << "\n";
    return pid;
}

int handle_window_result_posix(pid_t pid, const std::string& url, window::Result res, const std::string& reason,
                               const AppRuntime& runtime, std::ostream& err) {
    if (res == window::Result::Unavailable) {
        err << "tona: native window unavailable (" << reason << "); opening in browser\n";
        if (::isatty(STDOUT_FILENO) != 0) {
            std::printf("Sign in: %s\n", url.c_str());
            std::fflush(stdout);
        }
        const bool opened = runtime.open_browser ? runtime.open_browser(url) : open_url_in_browser(url);
        if (!opened) err << "tona: could not open browser; open " << url << "\n";
        return wait_child_posix(pid, true);
    }
    if (res == window::Result::Failed) err << "tona: native window failed: " << reason << "\n";
    ::kill(pid, SIGTERM);
    wait_child_posix(pid, false);
    return res == window::Result::Closed ? 0 : 1;
}

int run_native_posix(const fs::path& binary, const std::vector<std::string>& args, std::ostream& err,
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
    FILE* stream = ::fdopen(pipefd[0], "r");
    if (stream == nullptr) {
        ::close(pipefd[0]);
        ::kill(pid, SIGTERM);
        wait_child_posix(pid, false);
        return 1;
    }
    std::string url;
    const UrlReadState st = wait_sign_in_url_posix(stream, url);
    if (st != UrlReadState::Ready) {
        std::fclose(stream);
        if (st == UrlReadState::Invalid) {
            err << "tona: refused non-loopback sign-in URL from tona-app\n";
            ::kill(pid, SIGTERM);
            wait_child_posix(pid, false);
            return 1;
        }
        const int code = wait_child_posix(pid, false);
        return code != 0 ? code : 1;
    }
    // Drain stdout on a helper thread so tona-app never receives SIGPIPE while the window is open.
    std::thread drain([stream]() {
        char buf[256];
        while (std::fgets(buf, sizeof buf, stream) != nullptr) {
        }
        std::fclose(stream);
    });
    window::Spec spec;
    spec.url = url;
    std::string reason;
    const window::Result res = runtime.open_window(spec, reason);
    const int code = handle_window_result_posix(pid, url, res, reason, runtime, err);
    drain.join();
    return code;
}

#endif

}  // namespace

std::optional<fs::path> find_app_binary(const Env& env, const fs::path& self_exe) {
    const std::string app_name = install::exe_name("tona-app");
    std::error_code ec;
    if (!self_exe.empty() && !self_exe.parent_path().empty()) {
        fs::path sibling = self_exe.parent_path() / app_name;
        if (fs::is_regular_file(sibling, ec)) return sibling;
    }
    if (env.release) {
        if (!env.root.empty()) {
            fs::path installed = fs::path(env.root) / "current" / "bin" / app_name;
            if (fs::is_regular_file(installed, ec)) return installed;
        }
        return std::nullopt;
    }
    const std::string& base = !env.repo.empty() ? env.repo : env.root;
    if (!base.empty()) {
        fs::path built = fs::path(base) / "work" / "build" / "app" / app_name;
        if (fs::is_regular_file(built, ec)) return built;
    }
    return std::nullopt;
}

std::vector<std::string> build_app_args(const std::vector<std::string>& args, window::LaunchMode mode) {
    if (mode == window::LaunchMode::UrlOnly || mode == window::LaunchMode::Passthrough) return args;
    std::vector<std::string> forwarded;
    forwarded.reserve(args.size() + 1);
    bool has_open = false;
    bool has_print_url = false;
    for (const std::string& arg : args) {
        if (is_no_open_flag(arg) || is_browser_flag(arg)) continue;
        if (mode == window::LaunchMode::Native && is_open_flag(arg)) continue;
        if (is_open_flag(arg)) has_open = true;
        if (is_print_url_flag(arg)) has_print_url = true;
        forwarded.push_back(arg);
    }
    if (mode == window::LaunchMode::Browser && !has_open) forwarded.insert(forwarded.begin(), "--open");
    if (mode == window::LaunchMode::Native && !has_print_url) forwarded.insert(forwarded.begin(), "--print-url");
    return forwarded;
}

std::vector<std::string> build_app_args(const std::vector<std::string>& args) {
    const window::DisplayEnv headless_linux{.is_linux = true};
    return build_app_args(args, window::select_launch_mode(args, headless_linux));
}

int run_app_command_with(const Env& env, const std::vector<std::string>& args, std::ostream& err,
                         const fs::path& self_exe, const AppRuntime& runtime) {
    const fs::path exe = self_exe.empty() ? fs::path(install::self_exe()) : self_exe;
    const std::optional<fs::path> binary = find_app_binary(env, exe);
    if (!binary) {
        if (env.release) {
            err << "tona: tona-app not found next to tona; reinstall or run tona update\n";
        } else {
            err << "tona: tona-app is not built yet; run just app\n";
        }
        return 1;
    }
    const window::LaunchMode mode = window::select_launch_mode(args, runtime.display);
    const std::vector<std::string> forwarded = build_app_args(args, mode);
    if (mode == window::LaunchMode::Native) {
#ifdef _WIN32
        return run_native_win32(*binary, forwarded, err, runtime);
#else
        return run_native_posix(*binary, forwarded, err, runtime);
#endif
    }
#ifdef _WIN32
    return spawn_app_win32(*binary, forwarded, err);
#else
    return spawn_app_posix(*binary, forwarded, err);
#endif
}

int run_app_command(const Env& env, const std::vector<std::string>& args, std::ostream& err, const fs::path& self_exe) {
    return run_app_command_with(env, args, err, self_exe, AppRuntime{});
}

}  // namespace tona::client
