// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/sys.h"

#ifndef _WIN32
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#ifdef __APPLE__
#include <crt_externs.h>
#include <libproc.h>
#endif
#endif

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "update/config.h"

#if !defined(_WIN32) && !defined(__APPLE__)
extern char** environ;
#endif

namespace tona::install {

std::string read_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

std::string trim(const std::string& s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return {};
    return s.substr(b, s.find_last_not_of(" \t\r\n") - b + 1);
}

std::string home() {
    if (const char* h = std::getenv("HOME"); h && *h) return h;
#ifdef _WIN32
    if (const char* u = std::getenv("USERPROFILE"); u && *u) return u;
#endif
    return {};
}

std::string self_exe() { return update::self_exe(); }

std::optional<std::string> which(const std::string& cmd) {
    const char* path = std::getenv("PATH");
    if (!path) return std::nullopt;
    std::istringstream dirs(path);
#ifdef _WIN32
    std::error_code ec;
    for (std::string d; std::getline(dirs, d, ';');) {
        if (d.empty()) continue;
        for (const char* ext : {"", ".exe", ".cmd", ".bat"}) {
            const std::filesystem::path p = std::filesystem::path(d) / (cmd + ext);
            if (std::filesystem::is_regular_file(p, ec)) return p.string();
        }
    }
#else
    for (std::string d; std::getline(dirs, d, ':');) {
        std::string p = (d.empty() ? "." : d) + "/" + cmd;
        if (access(p.c_str(), X_OK) == 0) return p;
    }
#endif
    return std::nullopt;
}

#ifndef _WIN32
namespace {

// Starts `argv` directly with stdout and stderr on a pipe; returns the read end and the child's pid (-1 on failure).
std::pair<int, pid_t> spawn_argv(const std::vector<std::string>& argv) {
    if (argv.empty()) return {-1, -1};
    int fds[2];
    if (pipe(fds) != 0) return {-1, -1};
    std::vector<char*> args;
    args.reserve(argv.size() + 1);
    for (const std::string& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);
    const pid_t pid = fork();
    if (pid < 0) {
        close(fds[0]), close(fds[1]);
        return {-1, -1};
    }
    if (pid == 0) {
        dup2(fds[1], STDOUT_FILENO), dup2(fds[1], STDERR_FILENO);
        close(fds[0]), close(fds[1]);
        execvp(args[0], args.data());
        _exit(127);
    }
    close(fds[1]);
    return {fds[0], pid};
}

// Reads the pipe to its end, handing out each complete line (\n or \r ends one).
void read_lines(int fd, RunResult& r, const std::function<void(const std::string&)>& on_line) {
    std::string line;
    char buf[4096];
    for (ssize_t n; (n = read(fd, buf, sizeof buf)) != 0;) {
        if (n < 0 && errno == EINTR) continue;  // a signal (e.g. terminal resize) must not end the read early
        if (n < 0) break;
        for (ssize_t i = 0; i < n; i++) {
            const char c = buf[i];
            r.out.push_back(c);
            if (c != '\n' && c != '\r') {
                line.push_back(c);
                continue;
            }
            if (on_line && !line.empty()) on_line(line);
            line.clear();
        }
    }
    if (on_line && !line.empty()) on_line(line);
}

}  // namespace

RunResult run_process(const std::vector<std::string>& argv, const std::function<void(const std::string&)>& on_line) {
    if (argv.empty()) return {};
    RunResult r;
    const auto [fd, pid] = spawn_argv(argv);
    if (fd < 0) return r;
    read_lines(fd, r, on_line);
    close(fd);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
    }
    r.status = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    return r;
}

RunResult run(const std::string& cmd, const std::function<void(const std::string&)>& on_line) {
    return run_process({"/bin/sh", "-c", cmd}, on_line);
}
#endif

std::string quote(const std::string& s) {
    std::string q = "'";
    for (char c : s) q += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return q + "'";
}

std::string shell_arg(const std::string& s) {
#ifdef _WIN32
    return quote_cmd_arg(s);
#else
    return quote(s);
#endif
}

std::string config_dir() {
#ifdef _WIN32
    if (const char* app = std::getenv("LOCALAPPDATA"); app && *app) return std::string(app) + "\\tona\\config";
#endif
    return home() + "/.config/tona";
}

std::string exe_name(const std::string& base) {
#ifdef _WIN32
    return base + ".exe";
#else
    return base;
#endif
}

std::string with_separators(const std::string& p, bool windows) {
    std::string out = p;
    if (windows) std::replace(out.begin(), out.end(), '/', '\\');
    return out;
}

std::string native_path(const std::string& p) {
#ifdef _WIN32
    return with_separators(p, true);
#else
    return p;
#endif
}

std::string display_path(const std::string& path, const std::string& home, bool windows) {
    std::string p = with_separators(path, windows);
    const std::string h = with_separators(home, windows);
    const char sep = windows ? '\\' : '/';
    if (h.empty() || !p.starts_with(h)) return p;
    // "~" only for the home folder itself or a path inside it, never for a sibling such as /home/me2
    if (p.size() == h.size()) return "~";
    return p[h.size()] == sep ? "~" + p.substr(h.size()) : std::move(p);
}

std::string short_path(const std::string& path) {
#ifdef _WIN32
    return display_path(path, home(), true);
#else
    return display_path(path, home(), false);
#endif
}

#ifndef _WIN32

namespace {

char** current_environ() {
#ifdef __APPLE__
    return *_NSGetEnviron();
#else
    return environ;
#endif
}

// Builds a merged environment array in the parent before fork() so the child calls only async-signal-safe syscalls.
std::vector<std::string> merge_posix_env(char* const* base_env,
                                         const std::vector<std::pair<std::string, std::string>>& overrides) {
    std::map<std::string, std::string> merged;
    for (char* const* p = base_env; p != nullptr && *p != nullptr; ++p) {
        const std::string_view entry(*p);
        if (const size_t eq = entry.find('='); eq != std::string_view::npos && eq > 0)
            merged[std::string(entry.substr(0, eq))] = std::string(entry.substr(eq + 1));
    }
    for (const auto& [name, value] : overrides)
        if (!name.empty() && !name.contains('=')) merged[name] = value;
    std::vector<std::string> out;
    out.reserve(merged.size());
    for (const auto& [k, v] : merged) {
        std::string& line = out.emplace_back();
        line.reserve(k.size() + 1 + v.size()), line.append(k), line.push_back('='), line.append(v);
    }
    return out;
}

// Async-signal-safe stdio redirection in the forked child. Moves colliding descriptors out of 0/1/2 first, and clears
// FD_CLOEXEC via fcntl() when open() already landed directly on its target descriptor.
bool redirect_stdio(int in, int log) {
    if (in == STDOUT_FILENO || in == STDERR_FILENO) {
        const int moved = fcntl(in, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
        if (moved < 0) return false;
        in = moved;
    }
    if (log == STDIN_FILENO) {
        const int moved = fcntl(log, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
        if (moved < 0) return false;
        log = moved;
    }
    const bool ok_in = (in == STDIN_FILENO) ? (fcntl(in, F_SETFD, 0) == 0) : (dup2(in, STDIN_FILENO) >= 0);
    const bool ok_out = (log == STDOUT_FILENO) ? (fcntl(log, F_SETFD, 0) == 0) : (dup2(log, STDOUT_FILENO) >= 0);
    const bool ok_err = (log == STDERR_FILENO) ? (fcntl(log, F_SETFD, 0) == 0) : (dup2(log, STDERR_FILENO) >= 0);
    return ok_in && ok_out && ok_err;
}

}  // namespace

uint32_t spawn_detached(const std::vector<std::string>& argv,
                        const std::vector<std::pair<std::string, std::string>>& env, const std::string& log_file) {
    if (argv.empty()) return 0;
    if (const std::filesystem::path parent = std::filesystem::path(log_file).parent_path(); !parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
    }
    std::vector<char*> args;
    args.reserve(argv.size() + 1);
    for (const std::string& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);
    std::vector<std::string> env_storage = merge_posix_env(current_environ(), env);
    std::vector<char*> envp;
    envp.reserve(env_storage.size() + 1);
    for (std::string& e : env_storage) envp.push_back(e.data());
    envp.push_back(nullptr);
    const char* exe_path = args[0];
    const char* log_path = log_file.c_str();

    const pid_t pid = fork();
    if (pid != 0) return pid < 0 ? 0 : static_cast<uint32_t>(pid);
    setsid();
    const int log = open(log_path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    const int in = open("/dev/null", O_RDONLY | O_CLOEXEC);
    if (log < 0 || in < 0 || !redirect_stdio(in, log)) _exit(126);
    execve(exe_path, args.data(), envp.data());
    _exit(127);
}

namespace {

bool is_zombie(uint32_t pid) {
#ifdef __APPLE__
    constexpr uint32_t kMacZombie = 5;  // SZOMB in XNU <sys/proc.h> (not exposed to userspace on newer macOS SDKs)
    struct proc_bsdinfo info{};
    return proc_pidinfo(static_cast<int>(pid), PROC_PIDTBSDINFO, 0, &info, sizeof info) > 0 &&
           info.pbi_status == kMacZombie;
#else
    const std::string stat = read_file("/proc/" + std::to_string(pid) + "/stat");
    const size_t rparen = stat.rfind(')');
    return rparen != std::string::npos && rparen + 2 < stat.size() && stat[rparen + 2] == 'Z';
#endif
}

bool wait_dead(uint32_t pid, int wait_ms) {
    for (int waited = 0; waited <= wait_ms; waited += 10) {
        if (!process_alive(pid)) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return !process_alive(pid);
}

}  // namespace

bool process_alive(uint32_t pid) {
    if (pid == 0) return false;
    int st = 0;
    if (waitpid(static_cast<pid_t>(pid), &st, WNOHANG) > 0) return false;  // a child of ours that has ended
    if (kill(static_cast<pid_t>(pid), 0) != 0 && errno != EPERM) return false;
    return !is_zombie(pid);
}

std::string process_name(uint32_t pid) {
#ifdef __APPLE__
    // no /proc: the file name of the executable of the process (the name of a link to it is not kept)
    char path[PROC_PIDPATHINFO_MAXSIZE] = {};
    if (proc_pidpath(static_cast<int>(pid), path, sizeof path) <= 0) return {};
    return std::filesystem::path(path).filename().string();
#else
    return trim(read_file("/proc/" + std::to_string(pid) + "/comm"));
#endif
}

uint32_t current_pid() { return static_cast<uint32_t>(getpid()); }

std::string process_path(uint32_t pid) {
#ifdef __APPLE__
    char path[PROC_PIDPATHINFO_MAXSIZE] = {};
    return proc_pidpath(static_cast<int>(pid), path, sizeof path) > 0 ? std::string(path) : std::string();
#else
    std::error_code ec;
    std::string p = std::filesystem::read_symlink("/proc/" + std::to_string(pid) + "/exe", ec).string();
    constexpr std::string_view kDeleted = " (deleted)";  // the kernel's mark for a replaced or removed program
    if (p.ends_with(kDeleted)) p.resize(p.size() - kDeleted.size());
    return ec ? std::string() : p;
#endif
}

bool terminate_process(uint32_t pid, int wait_ms) {
    if (kill(static_cast<pid_t>(pid), SIGTERM) != 0) return !process_alive(pid);
    if (wait_dead(pid, wait_ms)) return true;
    kill(static_cast<pid_t>(pid), SIGKILL);
    return wait_dead(pid, 5000);
}

#endif

std::string absolute_dir(const std::string& path) {
    if (path.empty()) return {};
    std::error_code ec;
    const std::filesystem::path abs = std::filesystem::absolute(path, ec);
    if (ec) return path;
    std::string out = abs.lexically_normal().string();
    while (out.size() > 1 && (out.back() == '/' || out.back() == '\\')) {
        if (out.size() == 3 && out[1] == ':') break;
        out.pop_back();
    }
    return out;
}

}  // namespace tona::install
