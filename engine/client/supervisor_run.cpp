// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/supervisor_run.h"

#ifdef _WIN32
#include <windows.h>

#include <filesystem>

#include "base/stop_event.h"
#include "core/sys.h"
#else
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <thread>

#include "base/parent_watch.h"
#endif

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ostream>

#include "client/server_log.h"
#include "core/sys.h"

namespace tona::client {

namespace {

using std::chrono::milliseconds;

SupervisorHooks base_hooks(std::ostream& err, const std::string& log_file, const std::string& restarting_file) {
    SupervisorHooks h;
    h.restarting = [restarting_file](bool on) {
        std::error_code ec;
        if (restarting_file.empty()) return;
        if (on)
            std::ofstream(restarting_file, std::ios::trunc) << "the server ended; it is started again\n";
        else
            std::filesystem::remove(restarting_file, ec);
    };
    h.now = [] { return SupClock::now(); };
    h.log = [&err](const std::string& line) { err << line << '\n'; };
    h.log_hint = "log: " + install::short_path(log_file);  // "~/..." survives the shortening of paths in `tona status`
    h.reason = [log_file] { return shorten_error(last_error_of_file(log_file), 0); };
    return h;
}

#ifndef _WIN32

// A lock-free atomic may be written in a signal handler (C++ [support.signal]); the handler can run on any thread, so
// volatile sig_atomic_t would be a data race between it and the supervisor loop
std::atomic<int> g_stop{0};
static_assert(std::atomic<int>::is_always_lock_free);

void on_stop_signal(int) { g_stop.store(1, std::memory_order_relaxed); }

void install_stop_handlers() {
    g_stop.store(0, std::memory_order_relaxed);
    struct sigaction sa{};
    sa.sa_handler = on_stop_signal;  // no SA_RESTART: a wait in progress ends at once
    sigemptyset(&sa.sa_mask);
    for (const int s : {SIGTERM, SIGINT, SIGHUP}) sigaction(s, &sa, nullptr);
}

// Child side of the fork. The server must not outlive this process: a supervisor that is killed outright (not stopped)
// would leave a server that nobody restarts and that blocks the port. The server gets the read end of a pipe whose
// write end only this process holds (base/parent_watch.h); it stops itself when the pipe closes.
[[noreturn]] void exec_server(const std::vector<std::string>& argv, int parent_pipe_read) {
    sigset_t none;
    sigemptyset(&none);
    sigprocmask(SIG_SETMASK, &none, nullptr);
    setenv(base::kParentPipeEnv, std::to_string(parent_pipe_read).c_str(), 1);
    std::vector<char*> args;
    args.reserve(argv.size() + 1);
    for (const std::string& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);
    execv(args[0], args.data());
    const std::string msg = std::string("tona: cannot start ") + argv[0] + ": " + std::strerror(errno) + "\n";
    const ssize_t ignored = write(STDERR_FILENO, msg.data(), msg.size());
    (void)ignored;
    _exit(127);
}

struct PosixChild {
    pid_t pid = -1;
    int parent_pipe = -1;  // write end; closes with this process
};

std::optional<ChildExit> reap(PosixChild& c, milliseconds ms) {
    const auto end = SupClock::now() + ms;
    for (;;) {
        int status = 0;
        const pid_t r = waitpid(c.pid, &status, WNOHANG);
        if (r == c.pid) {
            c.pid = -1;
            if (WIFSIGNALED(status)) return ChildExit{0, WTERMSIG(status)};
            return ChildExit{WIFEXITED(status) ? WEXITSTATUS(status) : 1, 0};
        }
        if (r < 0 && errno != EINTR) return c.pid = -1, ChildExit{1, 0};  // not our child any more
        if (SupClock::now() >= end) return std::nullopt;
        std::this_thread::sleep_for(milliseconds(20));
    }
}

SupervisorHooks posix_hooks(const std::vector<std::string>& argv, PosixChild& c, std::ostream& err,
                            const std::string& log_file, const std::string& restarting_file) {
    SupervisorHooks h = base_hooks(err, log_file, restarting_file);
    h.spawn = [&argv, &c, &err] {
        if (c.parent_pipe >= 0) close(c.parent_pipe);
        c.parent_pipe = -1;
        int p[2];
        if (pipe(p) != 0) return err << "tona: cannot start " << argv[0] << ": " << std::strerror(errno) << '\n', false;
        fcntl(p[1], F_SETFD, FD_CLOEXEC);  // the server must not hold the write end, or the pipe would never close
        const pid_t pid = fork();
        if (pid < 0) {
            err << "tona: cannot start " << argv[0] << ": " << std::strerror(errno) << '\n';
            return close(p[0]), close(p[1]), false;
        }
        if (pid == 0) exec_server(argv, p[0]);
        close(p[0]);
        c.parent_pipe = p[1];
        c.pid = pid;
        return true;
    };
    h.wait = [&c](milliseconds ms) { return reap(c, ms); };
    h.stop_requested = [] { return g_stop.load(std::memory_order_relaxed) != 0; };
    h.ask_stop = [&c] {
        if (c.pid > 0) kill(c.pid, SIGTERM);
    };
    h.kill = [&c] {
        if (c.pid > 0) kill(c.pid, SIGKILL);
    };
    h.sleep = [](milliseconds ms) {
        for (auto left = ms; left.count() > 0 && g_stop.load(std::memory_order_relaxed) == 0; left -= milliseconds(50))
            std::this_thread::sleep_for(std::min(left, milliseconds(50)));
    };
    return h;
}

#else  // _WIN32

HANDLE g_stop_event = nullptr;

BOOL WINAPI on_console_event(DWORD type) {
    switch (type) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
        case CTRL_CLOSE_EVENT:
        case CTRL_LOGOFF_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            if (g_stop_event) SetEvent(g_stop_event);
            return TRUE;
        default:
            return FALSE;
    }
}

std::string narrow(const std::wstring& w) { return std::string(w.begin(), w.end()); }  // the name is ASCII

struct WinChild {
    HANDLE job = nullptr;
    HANDLE process = nullptr;
    HANDLE stop = nullptr;
    bool stop_seen = false;
};

// The server runs in a job that ends with this process (a child of a process that was ended would run on), is created
// suspended so that it is in the job before it can start a child of its own, and gets this process's standard handles
// (`tona start` pointed them at server.log).
bool spawn_in_job(const std::vector<std::string>& argv, WinChild& c, std::ostream& err) {
    std::error_code ec;
    if (argv.empty() || !std::filesystem::is_regular_file(argv[0], ec))
        return err << "tona: cannot start " << (argv.empty() ? std::string("server") : argv[0]) << '\n', false;
    std::string cmd = install::join_win_cmdline(argv);
    STARTUPINFOA si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE), si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(argv[0].c_str(), cmd.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED | CREATE_NO_WINDOW,
                        nullptr, nullptr, &si, &pi))
        return err << "tona: cannot start " << argv[0] << ": error " << GetLastError() << '\n', false;
    if (!AssignProcessToJobObject(c.job, pi.hProcess)) {
        err << "tona: cannot assign the server to a job: error " << GetLastError() << '\n';
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return false;
    }
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    c.process = pi.hProcess;
    return true;
}

std::optional<ChildExit> wait_child(WinChild& c, milliseconds ms) {
    HANDLE handles[2] = {c.process, c.stop};
    const DWORD n = c.stop_seen ? 1 : 2;  // a set event would end every wait at once
    const DWORD r = WaitForMultipleObjects(n, handles, FALSE, static_cast<DWORD>(ms.count()));
    if (r == WAIT_OBJECT_0 + 1) return c.stop_seen = true, std::nullopt;
    if (r != WAIT_OBJECT_0) return std::nullopt;
    DWORD code = 1;
    GetExitCodeProcess(c.process, &code);
    CloseHandle(c.process);
    c.process = nullptr;
    return ChildExit{static_cast<int>(code), 0};
}

SupervisorHooks win_hooks(const std::vector<std::string>& argv, WinChild& c, std::ostream& err,
                          const std::string& log_file, const std::string& restarting_file) {
    SupervisorHooks h = base_hooks(err, log_file, restarting_file);
    h.spawn = [&argv, &c, &err] { return spawn_in_job(argv, c, err); };
    h.wait = [&c](milliseconds ms) { return wait_child(c, ms); };
    h.stop_requested = [&c] { return c.stop_seen || (c.stop_seen = WaitForSingleObject(c.stop, 0) == WAIT_OBJECT_0); };
    h.ask_stop = [] {};  // the server waits on the same event
    h.kill = [&c] {
        if (c.process) TerminateProcess(c.process, 1);
    };
    h.sleep = [&c](milliseconds ms) {
        if (!c.stop_seen && WaitForSingleObject(c.stop, static_cast<DWORD>(ms.count())) == WAIT_OBJECT_0)
            c.stop_seen = true;
    };
    return h;
}

int run_windows(const std::vector<std::string>& argv, const std::string& log_file, const std::string& restarting_file,
                const RestartLimits& limits, std::ostream& err) {
    WinChild c;
    c.stop = base::create_stop_event(GetCurrentProcessId());
    c.job = CreateJobObjectA(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION lim{};
    lim.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!c.stop || !c.job || !SetInformationJobObject(c.job, JobObjectExtendedLimitInformation, &lim, sizeof lim)) {
        err << "tona: cannot set up the supervisor of the server: error " << GetLastError() << '\n';
        return 1;
    }
    g_stop_event = c.stop;
    SetConsoleCtrlHandler(on_console_event, TRUE);
    _putenv_s(base::kStopEventEnv, narrow(base::stop_event_name(GetCurrentProcessId())).c_str());
    const SupervisorResult r = supervise(win_hooks(argv, c, err, log_file, restarting_file), limits);
    SetConsoleCtrlHandler(on_console_event, FALSE);
    g_stop_event = nullptr;
    CloseHandle(c.job);  // ends a server that is still there
    CloseHandle(c.stop);
    return exit_code_of(r.end);
}

#endif

}  // namespace

int run_supervised(const std::vector<std::string>& argv, const std::string& log_file,
                   const std::string& restarting_file, const RestartLimits& limits, std::ostream& err) {
#ifdef _WIN32
    return run_windows(argv, log_file, restarting_file, limits, err);
#else
    install_stop_handlers();
    PosixChild child;
    const SupervisorResult r = supervise(posix_hooks(argv, child, err, log_file, restarting_file), limits);
    return exit_code_of(r.end);
#endif
}

}  // namespace tona::client
