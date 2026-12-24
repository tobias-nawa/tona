// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Windows implementations of process control for update/switch.h and update/script_service.h.
#include <windows.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "base/stop_event.h"
#include "update/script_service.h"
#include "update/switch.h"

namespace fs = std::filesystem;

namespace tona::update {

namespace {

using Clock = std::chrono::steady_clock;

// Quoting matching Microsoft's CommandLineToArgvW rules
std::string quote_arg(const std::string& arg) {
    if (!arg.empty() && arg.find_first_of(" \t\n\v\"") == std::string::npos) return arg;
    std::string out = "\"";
    size_t slashes = 0;
    for (const char c : arg) {
        if (c == '\\') {
            slashes++;
        } else if (c == '"') {
            out.append(slashes * 2 + 1, '\\');
            out.push_back('"');
            slashes = 0;
        } else {
            out.append(slashes, '\\');
            out.push_back(c);
            slashes = 0;
        }
    }
    out.append(slashes * 2, '\\');
    out.push_back('"');
    return out;
}

std::string build_cmdline(const std::vector<std::string>& argv) {
    std::string cmd;
    for (size_t i = 0; i < argv.size(); i++) {
        if (i > 0) cmd.push_back(' ');
        cmd += quote_arg(argv[i]);
    }
    return cmd;
}

int read_pid(const std::string& file) {
    std::ifstream in(file);
    long pid = 0;
    in >> pid;
    return in && pid > 1 && pid < (1L << 30) ? static_cast<int>(pid) : 0;
}

bool wait_gone(int pid, int seconds) {
    const auto end = Clock::now() + std::chrono::seconds(seconds);
    while (process_running(pid)) {
        if (Clock::now() >= end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return true;
}

bool stop_server(const ScriptService& s, std::string& why) {
    const int pid = read_pid(s.pid_file);
    if (const std::string name = process_name(pid); pid > 0 && (name == "tona-server" || name == "tona")) {
        // The supervisor of the server first: it lets the server write what it holds. After the grace time, or when the
        // process is no supervisor (an older version), the process is ended.
        const bool stopped =
            base::request_stop(static_cast<unsigned long>(pid)) && wait_gone(pid, base::kAskedStopWaitMs / 1000);
        if (HANDLE h =
                stopped ? nullptr : OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, static_cast<DWORD>(pid))) {
            TerminateProcess(h, 0);
            CloseHandle(h);
        }
        if (!wait_gone(pid, s.stop_seconds)) {
            why = "the old server (pid " + std::to_string(pid) + ") does not exit";
            return false;
        }
    }
    std::error_code ec;
    fs::remove(s.pid_file, ec);
    return true;
}

bool address_free(const ScriptService& s) {
    const auto end = Clock::now() + std::chrono::seconds(5);
    while (server_answers(s.status_url, s.api_key)) {
        if (Clock::now() >= end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return true;
}

// Copies the current environment block and sets `key=value` with MSDN case-insensitive ordering and deduplication.
std::vector<char> env_with(const std::string& key, const std::string& value) {
    std::vector<std::string> existing;
    if (LPCH raw = GetEnvironmentStringsA()) {
        for (const char* p = raw; *p;) {
            existing.emplace_back(p);
            p += existing.back().size() + 1;
        }
        FreeEnvironmentStringsA(raw);
    }
    return build_win_env_block(existing, key, value);
}

// Spawns the detached service with PROC_THREAD_ATTRIBUTE_HANDLE_LIST so only the explicit stdio handles are inherited.
bool create_service_process(const std::string& program, std::string& cmd, std::vector<char>& env, HANDLE in, HANDLE log,
                            PROCESS_INFORMATION& pi) {
    HANDLE handles[2] = {in, log};
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    if (size == 0) return false;
    std::vector<char> storage(size);
    auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
    if (!InitializeProcThreadAttributeList(list, 1, 0, &size)) return false;
    if (!UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles, sizeof handles, nullptr,
                                   nullptr)) {
        DeleteProcThreadAttributeList(list);
        return false;
    }
    STARTUPINFOEXA si{};
    si.StartupInfo.cb = sizeof si;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = in;
    si.StartupInfo.hStdOutput = log;
    si.StartupInfo.hStdError = log;
    si.lpAttributeList = list;
    const DWORD flags = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP | EXTENDED_STARTUPINFO_PRESENT;
    const bool ok = CreateProcessA(program.c_str(), cmd.data(), nullptr, nullptr, TRUE, flags, env.data(), nullptr,
                                   &si.StartupInfo, &pi) != 0;
    DeleteProcThreadAttributeList(list);
    return ok;
}

std::string win_system_dir() {
    char buf[MAX_PATH];
    const UINT n = GetSystemDirectoryA(buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return {};
    return std::string(buf, n);
}

std::string win_path_env() {
    const DWORD needed = GetEnvironmentVariableA("PATH", nullptr, 0);
    if (needed == 0) return {};
    std::string out(needed, '\0');
    const DWORD got = GetEnvironmentVariableA("PATH", out.data(), needed);
    if (got == 0 || got >= needed) return {};
    out.resize(got);
    return out;
}

}  // namespace

bool run_command(const std::vector<std::string>& argv, int seconds, std::string& why) {
    if (argv.empty()) return false;
    const std::string app = resolve_win_executable(argv[0], win_system_dir(), win_path_env());
    if (app.empty()) {
        why = "cannot find " + argv[0];
        return false;
    }
    std::string cmd = build_cmdline(argv);
    STARTUPINFOA si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(app.c_str(), cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si,
                        &pi)) {
        why = "cannot start " + argv[0];
        return false;
    }
    const DWORD timeout_ms = seconds > 0 ? static_cast<DWORD>(seconds) * 1000 : 0;
    const DWORD wait = WaitForSingleObject(pi.hProcess, timeout_ms);
    if (wait == WAIT_TIMEOUT) {
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 5000);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        why = argv[0] + " timed out";
        return false;
    }
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (wait == WAIT_OBJECT_0 && code == 0) return true;
    why = argv[0] + " failed";
    return false;
}

bool process_running(int pid) {
    if (pid <= 0) return false;
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (!h) return GetLastError() == ERROR_ACCESS_DENIED;
    DWORD code = 0;
    const bool alive = GetExitCodeProcess(h, &code) != 0 && code == STILL_ACTIVE;
    CloseHandle(h);
    return alive;
}

std::string process_name(int pid) {
    if (pid <= 0) return {};
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (!h) return {};
    char buf[32768];
    DWORD size = sizeof buf;
    const bool ok = QueryFullProcessImageNameA(h, 0, buf, &size) != 0;
    CloseHandle(h);
    return ok ? fs::path(std::string(buf, size)).stem().string() : std::string();
}

bool restart_script_service(const ScriptService& s, std::string& why) {
    if (!stop_server(s, why)) return false;
    if (!address_free(s)) {
        why = "a server that tona start did not start answers at " + s.status_url + "; stop it first";
        return false;
    }
    std::error_code ec;
    fs::create_directories(fs::path(s.pid_file).parent_path(), ec);
    fs::create_directories(fs::path(s.log_file).parent_path(), ec);
    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE log_h = CreateFileA(s.log_file.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                               OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE nul_h = CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
    if (log_h == INVALID_HANDLE_VALUE || nul_h == INVALID_HANDLE_VALUE) {
        if (log_h != INVALID_HANDLE_VALUE) CloseHandle(log_h);
        if (nul_h != INVALID_HANDLE_VALUE) CloseHandle(nul_h);
        why = "cannot open log or NUL handle for " + s.program;
        return false;
    }
    std::string cmd = build_cmdline({s.program, "start", "--foreground"});
    std::vector<char> env = env_with("TONA_INSTALL_DIR", s.install_dir);
    PROCESS_INFORMATION pi{};
    const bool ok = create_service_process(s.program, cmd, env, nul_h, log_h, pi);
    CloseHandle(log_h);
    CloseHandle(nul_h);
    if (!ok) {
        why = "cannot start " + s.program;
        return false;
    }
    std::ofstream(s.pid_file) << pi.dwProcessId << "\n";
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return true;
}

}  // namespace tona::update
