// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/foreground.h"

#ifdef _WIN32
#include <direct.h>
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <sstream>
#include <vector>

#include "core/release_steps.h"
#include "core/sys.h"

namespace fs = std::filesystem;

namespace tona::client {

ForegroundPlan plan_foreground(const Env& env) {
    ForegroundPlan p;
    if (!env.release) {
        p.error = "start --foreground is for a release installation; a checkout starts with just start";
        return p;
    }
    const install::Settings s = load_settings(env);
    const install::UnitSpec spec = install::unit_spec(s, env.target());
    if (spec.model_file.empty() || !fs::exists(spec.model_file)) {
        const std::string why = s.model.empty()           ? "no model configured"
                                : spec.model_file.empty() ? "unknown model " + s.model
                                                          : "model file missing: " + spec.model_file;
        p.error = why + "; run tona setup";
        return p;
    }
    p.launch = install::server_launch(spec, env.macos, env.windows);
    p.ram_gb = spec.ram_gb;
    return p;
}

std::string own_unit_name(const std::string& cgroup_text) {
    std::istringstream in(cgroup_text);
    std::string line, last;
    while (std::getline(in, line))
        if (!line.empty()) last = line;
    const size_t slash = last.rfind('/');
    const std::string leaf = slash == std::string::npos ? last : last.substr(slash + 1);
    return leaf.ends_with(".service") ? leaf : std::string();
}

namespace {

// MemoryMax follows the RAM limit of tona.conf, which the unit does not know. A warning, not a stop: the server keeps
// to TONA_RAM_GB itself, the cgroup limit is the second line of defence.
void limit_memory(double ram_gb, std::ostream& err) {
    std::ifstream in("/proc/self/cgroup");
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string unit = own_unit_name(ss.str());
    if (unit.empty() || ram_gb <= 0) return;
    const install::RunResult r =
        install::run("systemctl --user set-property --runtime " + install::quote(unit) +
                     " MemoryMax=" + std::to_string(install::memory_max_bytes(ram_gb)) + " MemorySwapMax=0 2>&1");
    if (r.status != 0)
        err << "tona: could not set the memory limit of " << unit << ": " << install::trim(r.out) << "\n";
}

// macOS and Windows: the pid file that `tona stop` reads. macOS: the server keeps this pid through the exec; Windows:
// this process stays, the server is its child in a job that ends with it
void write_pid_file(const Env& env) {
    std::error_code ec;
    fs::create_directories(env.state_dir, ec);
#ifdef _WIN32
    std::ofstream(env.server_pid()) << _getpid() << "\n";
#else
    std::ofstream(env.server_pid()) << ::getpid() << "\n";
#endif
}

}  // namespace

namespace {

#ifdef _WIN32
// The server as a child that dies with this process: `tona stop` ends this process, and the job takes the server along
// (a child of a terminated process would otherwise run on). The server gets this process's standard handles, which
// `tona start` pointed at server.log.
int run_in_job(const std::vector<std::string>& argv, std::ostream& err) {
    std::string cmd = install::join_win_cmdline(argv);
    HANDLE job = CreateJobObjectA(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!job || !SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof limits)) {
        const DWORD e = GetLastError();
        if (job) CloseHandle(job);
        return err << "tona: cannot create the job of the server: error " << e << "\n", 1;
    }
    STARTUPINFOA si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE), si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION pi{};
    // suspended, so that the server is in the job before it can start a child of its own
    if (!CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED | CREATE_NO_WINDOW, nullptr,
                        nullptr, &si, &pi)) {
        const DWORD e = GetLastError();
        CloseHandle(job);
        err << "tona: cannot start " << argv[0] << ": error " << e << "\n";
        return 1;
    }
    if (!AssignProcessToJobObject(job, pi.hProcess)) {
        const DWORD e = GetLastError();
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        CloseHandle(job);
        err << "tona: cannot assign the server to a job: error " << e << "\n";
        return 1;
    }
    ResumeThread(pi.hThread);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    CloseHandle(job);
    return static_cast<int>(code);
}
#endif

}  // namespace

int run_foreground(const Env& env, std::ostream& err) {
    const ForegroundPlan p = plan_foreground(env);
    if (!p.error.empty()) return err << "tona: " << p.error << "\n", 1;
    if (env.background())
        write_pid_file(env);
    else
        limit_memory(p.ram_gb, err);
#ifdef _WIN32
    for (const auto& [name, value] : p.launch.env) _putenv_s(name.c_str(), value.c_str());
    if (_chdir(p.launch.workdir.c_str()) != 0) return err << "tona: cannot enter " << p.launch.workdir << "\n", 1;
    const int code = run_in_job(p.launch.argv, err);
    std::error_code ec;
    fs::remove(env.server_pid(), ec);
    return code;
#else
    for (const auto& [name, value] : p.launch.env) ::setenv(name.c_str(), value.c_str(), 1);
    if (::chdir(p.launch.workdir.c_str()) != 0) return err << "tona: cannot enter " << p.launch.workdir << "\n", 1;
    std::vector<char*> argv;
    argv.reserve(p.launch.argv.size() + 1);
    for (const std::string& a : p.launch.argv) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    ::execv(argv[0], argv.data());
    err << "tona: cannot start " << p.launch.argv[0] << ": " << std::strerror(errno) << "\n";
    return 1;
#endif
}

}  // namespace tona::client
