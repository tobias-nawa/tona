// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/sys.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <crt_externs.h>
#include <libproc.h>
#include <mach-o/dyld.h>
#endif
#endif

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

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

std::string self_exe() {
    std::error_code ec;
#if defined(_WIN32)
    char buf[32768];
    const DWORD n = GetModuleFileNameA(nullptr, buf, sizeof buf);
    if (n == 0 || n >= sizeof buf) return {};
    const std::filesystem::path real = std::filesystem::canonical(std::string(buf, n), ec);
    return ec ? std::string() : real.string();
#elif defined(__APPLE__)
    // macOS has no /proc: the loader holds the path, and canonical resolves its links as readlink does on Linux
    uint32_t n = 0;
    _NSGetExecutablePath(nullptr, &n);
    std::string p(n, '\0');
    if (_NSGetExecutablePath(p.data(), &n) != 0) return {};
    p.resize(std::strlen(p.c_str()));
    const std::filesystem::path real = std::filesystem::canonical(p, ec);
    return ec ? std::string() : real.string();
#else
    const std::filesystem::path real = std::filesystem::read_symlink("/proc/self/exe", ec);
    return ec ? std::string() : real.string();
#endif
}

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

namespace {

#ifdef _WIN32
void feed_chunk(const char* buf, DWORD n, RunResult& r, std::string& line,
                const std::function<void(const std::string&)>& on_line) {
    for (DWORD i = 0; i < n; i++) {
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
#else
// Starts "sh -c cmd" with stdout and stderr on a pipe; returns the read end and the child's pid (-1 on failure).
std::pair<int, pid_t> spawn(const std::string& cmd) {
    int fds[2];
    if (pipe(fds) != 0) return {-1, -1};
    const pid_t pid = fork();
    if (pid < 0) {
        close(fds[0]), close(fds[1]);
        return {-1, -1};
    }
    if (pid == 0) {
        dup2(fds[1], STDOUT_FILENO), dup2(fds[1], STDERR_FILENO);
        close(fds[0]), close(fds[1]);
        execl("/bin/sh", "sh", "-c", cmd.c_str(), static_cast<char*>(nullptr));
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
#endif

}  // namespace

RunResult run(const std::string& cmd, const std::function<void(const std::string&)>& on_line) {
    RunResult r;
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return r;
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOA si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr;
    si.hStdError = wr;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    std::string line_cmd = "cmd.exe /C " + cmd;
    PROCESS_INFORMATION pi{};
    const bool ok =
        CreateProcessA(nullptr, line_cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(wr);
    if (!ok) {
        CloseHandle(rd);
        return r;
    }
    std::string line;
    char buf[4096];
    for (DWORD n = 0; ReadFile(rd, buf, sizeof buf, &n, nullptr) && n > 0;) feed_chunk(buf, n, r, line, on_line);
    if (on_line && !line.empty()) on_line(line);
    CloseHandle(rd);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    r.status = static_cast<int>(code);
#else
    const auto [fd, pid] = spawn(cmd);
    if (fd < 0) return r;
    read_lines(fd, r, on_line);
    close(fd);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
    }
    r.status = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
#endif
    return r;
}

std::string quote(const std::string& s) {
    std::string q = "'";
    for (char c : s) q += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return q + "'";
}

std::string shell_arg(const std::string& s) {
#ifdef _WIN32
    return "\"" + s + "\"";  // a path never holds a quote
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

std::string native_path(const std::string& p) {
#ifdef _WIN32
    return std::filesystem::path(p).make_preferred().string();
#else
    return p;
#endif
}

#ifdef _WIN32

namespace {

std::wstring wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::string narrow(const std::wstring& w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

HANDLE open_inheritable(const std::wstring& path, DWORD access, DWORD disposition) {
    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    return CreateFileW(path.c_str(), access, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, disposition,
                       FILE_ATTRIBUTE_NORMAL, nullptr);
}

// Creates the process with only `handles` inherited (the caller reads a pipe until it closes: a server that held the
// pipe would keep the caller waiting for as long as it runs). Outside the caller's job when the job allows it.
bool create_detached(std::wstring& line, HANDLE in, HANDLE log, PROCESS_INFORMATION& pi) {
    HANDLE handles[2] = {in, log};
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    std::vector<char> storage(size);
    auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
    if (!InitializeProcThreadAttributeList(list, 1, 0, &size)) return false;
    UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles, sizeof handles, nullptr, nullptr);
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof si;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = in, si.StartupInfo.hStdOutput = log, si.StartupInfo.hStdError = log;
    si.lpAttributeList = list;
    const DWORD base = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | EXTENDED_STARTUPINFO_PRESENT;
    bool ok = CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, base | CREATE_BREAKAWAY_FROM_JOB, nullptr,
                             nullptr, &si.StartupInfo, &pi) != 0;
    if (!ok)  // a job that forbids breakaway: the process stays in it, which is what the job asked for
        ok = CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, base, nullptr, nullptr, &si.StartupInfo,
                            &pi) != 0;
    DeleteProcThreadAttributeList(list);
    return ok;
}

uint32_t spawn_detached_cmdline(const std::string& cmdline, const std::vector<std::pair<std::string, std::string>>& env,
                                const std::string& log_file) {
    if (cmdline.empty()) return 0;
    const bool nul_log = log_file == "NUL";
    std::error_code ec;
    if (!nul_log) std::filesystem::create_directories(std::filesystem::path(log_file).parent_path(), ec);
    HANDLE log = open_inheritable(wide(log_file), nul_log ? GENERIC_WRITE : FILE_APPEND_DATA,
                                  nul_log ? OPEN_EXISTING : OPEN_ALWAYS);
    HANDLE in = open_inheritable(L"NUL", GENERIC_READ, OPEN_EXISTING);
    if (log == INVALID_HANDLE_VALUE || in == INVALID_HANDLE_VALUE) {
        if (log != INVALID_HANDLE_VALUE) CloseHandle(log);
        if (in != INVALID_HANDLE_VALUE) CloseHandle(in);
        return 0;
    }
    for (const auto& [name, value] : env) SetEnvironmentVariableW(wide(name).c_str(), wide(value).c_str());
    std::wstring line = wide(cmdline);
    PROCESS_INFORMATION pi{};
    const bool ok = create_detached(line, in, log, pi);
    CloseHandle(log), CloseHandle(in);
    if (!ok) return 0;
    CloseHandle(pi.hThread), CloseHandle(pi.hProcess);
    return pi.dwProcessId;
}

}  // namespace

uint32_t spawn_detached(const std::vector<std::string>& argv,
                        const std::vector<std::pair<std::string, std::string>>& env, const std::string& log_file) {
    return argv.empty() ? 0 : spawn_detached_cmdline(join_win_cmdline(argv), env, log_file);
}

uint32_t spawn_cmd_detached(const std::string& script) {
    return script.empty() ? 0 : spawn_detached_cmdline(format_cmd_detached_cmdline(script), {}, "NUL");
}

bool process_alive(uint32_t pid) {
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return false;
    DWORD code = 0;
    const bool alive = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
    CloseHandle(h);
    return alive;
}

std::string process_name(uint32_t pid) {
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return {};
    wchar_t buf[32768];
    DWORD n = static_cast<DWORD>(std::size(buf));
    std::string name;
    if (QueryFullProcessImageNameW(h, 0, buf, &n))
        name = narrow(std::filesystem::path(std::wstring(buf, n)).filename().wstring());
    CloseHandle(h);
    return name;
}

bool terminate_process(uint32_t pid, int wait_ms) {
    HANDLE h = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, pid);
    if (!h) return !process_alive(pid);
    TerminateProcess(h, 1);
    const bool gone = WaitForSingleObject(h, static_cast<DWORD>(wait_ms)) == WAIT_OBJECT_0;
    CloseHandle(h);
    return gone;
}

#else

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

bool terminate_process(uint32_t pid, int wait_ms) {
    if (kill(static_cast<pid_t>(pid), SIGTERM) != 0) return !process_alive(pid);
    if (wait_dead(pid, wait_ms)) return true;
    kill(static_cast<pid_t>(pid), SIGKILL);
    return wait_dead(pid, 5000);
}

#endif

}  // namespace tona::install
