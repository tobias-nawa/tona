// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/app_cmd.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ostream>
#include <string_view>

#include "core/sys.h"

namespace fs = std::filesystem;

namespace tona::client {

namespace {

bool is_open_flag(std::string_view arg) {
    return arg == "--open" || arg == "-open" || arg.starts_with("--open=") || arg.starts_with("-open=");
}

bool is_help_flag(std::string_view arg) { return arg == "--help" || arg == "-h" || arg == "-help"; }

#ifdef _WIN32

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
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
    const BOOL ok = CreateProcessW(app.c_str(), cmdline.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
    if (!ok) {
        err << "tona: cannot start " << binary.string() << ": error " << GetLastError() << "\n";
        return 1;
    }
    SetConsoleCtrlHandler(nullptr, TRUE);
    WaitForSingleObject(pi.hProcess, INFINITE);
    SetConsoleCtrlHandler(nullptr, FALSE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(code);
}

#else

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

std::vector<std::string> build_app_args(const std::vector<std::string>& args) {
    bool add_open = args.empty() || args[0] != "url";
    std::vector<std::string> forwarded;
    forwarded.reserve(args.size() + 1);
    for (const std::string& arg : args) {
        if (arg == "--no-open" || arg == "-no-open") {
            add_open = false;
            continue;
        }
        if (is_open_flag(arg) || is_help_flag(arg)) add_open = false;
        forwarded.push_back(arg);
    }
    if (add_open) forwarded.insert(forwarded.begin(), "--open");
    return forwarded;
}

int run_app_command(const Env& env, const std::vector<std::string>& args, std::ostream& err, const fs::path& self_exe) {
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
    const std::vector<std::string> forwarded = build_app_args(args);
#ifdef _WIN32
    return spawn_app_win32(*binary, forwarded, err);
#else
    return spawn_app_posix(*binary, forwarded, err);
#endif
}

}  // namespace tona::client
