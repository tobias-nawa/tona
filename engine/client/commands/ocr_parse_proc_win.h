// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Windows zero-capability AppContainer subprocess launcher for `tona-parse.exe` (included by ocr_parse_proc.h).
#pragma once

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

// Keep <windows.h> above Win32 ACL headers so clang-format does not reorder them.
#include <accctrl.h>
#include <aclapi.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "client/commands/ocr_parse_env_win.h"

namespace tona::client::detail {

inline constexpr const wchar_t* kAppContainerProfileName = L"Tona.Parse.Sandbox";
inline constexpr const wchar_t* kAppContainerDisplayName = L"Tona Document Parser Sandbox";
inline constexpr const wchar_t* kAppContainerDescription = L"Zero-capability AppContainer for tona-parse";
// Job Object caps match app/internal/parseclient/appcontainer_windows.go and
// app/parse/internal/sandbox/sandbox_windows.go.
inline constexpr SIZE_T kSandboxJobMemoryBytes = SIZE_T{2} << 30;         // 2 GiB
inline constexpr LONGLONG kSandboxJobCpuTime100ns = 55LL * 10'000'000LL;  // 55 s in 100 ns ticks
inline constexpr DWORD kSandboxJobUiLimits = JOB_OBJECT_UILIMIT_DESKTOP | JOB_OBJECT_UILIMIT_DISPLAYSETTINGS |
                                             JOB_OBJECT_UILIMIT_EXITWINDOWS | JOB_OBJECT_UILIMIT_GLOBALATOMS |
                                             JOB_OBJECT_UILIMIT_HANDLES | JOB_OBJECT_UILIMIT_READCLIPBOARD |
                                             JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS | JOB_OBJECT_UILIMIT_WRITECLIPBOARD;

struct WinHandle {
    HANDLE handle = nullptr;
    WinHandle() = default;
    explicit WinHandle(HANDLE h) : handle(h) {}
    WinHandle(const WinHandle&) = delete;
    WinHandle& operator=(const WinHandle&) = delete;
    WinHandle(WinHandle&& other) noexcept : handle(std::exchange(other.handle, nullptr)) {}
    WinHandle& operator=(WinHandle&& other) noexcept {
        if (this != &other) reset(std::exchange(other.handle, nullptr));
        return *this;
    }
    ~WinHandle() { reset(); }
    bool valid() const { return handle != nullptr && handle != INVALID_HANDLE_VALUE; }
    HANDLE get() const { return handle; }
    HANDLE release() { return std::exchange(handle, nullptr); }
    void reset(HANDLE h = nullptr) {
        if (handle == h) return;
        if (valid()) CloseHandle(handle);
        handle = h;
    }
};

struct WinModule {
    HMODULE mod = nullptr;
    explicit WinModule(HMODULE m = nullptr) : mod(m) {}
    WinModule(const WinModule&) = delete;
    WinModule& operator=(const WinModule&) = delete;
    ~WinModule() {
        if (mod != nullptr) FreeLibrary(mod);
    }
    HMODULE get() const { return mod; }
};

struct WinSid {
    PSID sid = nullptr;
    WinSid() = default;
    WinSid(const WinSid&) = delete;
    WinSid& operator=(const WinSid&) = delete;
    ~WinSid() { reset(); }
    bool valid() const { return sid != nullptr; }
    PSID get() const { return sid; }
    void reset(PSID s = nullptr) {
        if (sid == s) return;
        if (sid != nullptr) FreeSid(sid);
        sid = s;
    }
};

struct WinLocalMem {
    void* ptr = nullptr;
    explicit WinLocalMem(void* p = nullptr) : ptr(p) {}
    WinLocalMem(const WinLocalMem&) = delete;
    WinLocalMem& operator=(const WinLocalMem&) = delete;
    ~WinLocalMem() {
        if (ptr != nullptr) LocalFree(ptr);
    }
};

inline bool fail_win32(std::string& err, const char* what, DWORD code = GetLastError()) {
    err = std::string(what) + " failed: error " + std::to_string(code);
    return false;
}

class ProcThreadAttrList {
public:
    ProcThreadAttrList() = default;
    ProcThreadAttrList(const ProcThreadAttrList&) = delete;
    ProcThreadAttrList& operator=(const ProcThreadAttrList&) = delete;
    ~ProcThreadAttrList() { reset(); }

    bool init(SECURITY_CAPABILITIES& sec_cap, HANDLE (&handles)[3], std::string& err) {
        reset();
        SIZE_T bytes = 0;
        if (InitializeProcThreadAttributeList(nullptr, 2, 0, &bytes)) {
            err = "InitializeProcThreadAttributeList unexpectedly succeeded with null buffer";
            return false;
        }
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || bytes == 0)
            return fail_win32(err, "InitializeProcThreadAttributeList(size)");
        storage_.assign((bytes + sizeof(uintptr_t) - 1) / sizeof(uintptr_t), 0);
        auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage_.data());
        if (!InitializeProcThreadAttributeList(list, 2, 0, &bytes))
            return fail_win32(err, "InitializeProcThreadAttributeList");
        list_ = list;
        if (!UpdateProcThreadAttribute(list_, 0, PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, &sec_cap, sizeof sec_cap,
                                       nullptr, nullptr)) {
            const DWORD code = GetLastError();
            reset();
            return fail_win32(err, "UpdateProcThreadAttribute(SECURITY_CAPABILITIES)", code);
        }
        if (!UpdateProcThreadAttribute(list_, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles, sizeof handles, nullptr,
                                       nullptr)) {
            const DWORD code = GetLastError();
            reset();
            return fail_win32(err, "UpdateProcThreadAttribute(HANDLE_LIST)", code);
        }
        return true;
    }

    LPPROC_THREAD_ATTRIBUTE_LIST get() const { return list_; }
    void reset() {
        if (list_ != nullptr) {
            DeleteProcThreadAttributeList(list_);
            list_ = nullptr;
        }
        storage_.clear();
    }

private:
    std::vector<uintptr_t> storage_;
    LPPROC_THREAD_ATTRIBUTE_LIST list_ = nullptr;
};

struct ParsePipesWin32 {
    WinHandle in_r, in_w, out_r, out_w, err_r, err_w;

    void close_child_ends() {
        in_r.reset();
        out_w.reset();
        err_w.reset();
    }
};

struct AppContainerSpawnArgs {
    const fs::path& binary;
    const std::vector<std::string>& args;
    PSID ac_sid = nullptr;
    const ParsePipesWin32& pipes;
};

inline std::string format_hresult(HRESULT hr) {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setw(8) << std::setfill('0') << static_cast<uint32_t>(hr);
    return oss.str();
}

inline std::wstring parse_utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

inline std::wstring read_systemroot_env() {
    const DWORD n = GetEnvironmentVariableW(L"SYSTEMROOT", nullptr, 0);
    if (n == 0) return {};
    std::wstring out(n, L'\0');
    const DWORD got = GetEnvironmentVariableW(L"SYSTEMROOT", out.data(), n);
    if (got == 0 || got >= n) return {};
    out.resize(got);
    return out;
}

inline bool ensure_appcontainer_sid(WinSid& out_sid, std::string& err) {
    using CreateProfileFn = HRESULT(WINAPI*)(PCWSTR, PCWSTR, PCWSTR, PSID_AND_ATTRIBUTES, DWORD, PSID*);
    using DeriveSidFn = HRESULT(WINAPI*)(PCWSTR, PSID*);

    WinModule userenv(LoadLibraryExW(L"userenv.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (userenv.get() == nullptr) {
        err = "cannot load userenv.dll: error " + std::to_string(GetLastError());
        return false;
    }
    const auto create_profile =
        reinterpret_cast<CreateProfileFn>(GetProcAddress(userenv.get(), "CreateAppContainerProfile"));
    const auto derive_sid =
        reinterpret_cast<DeriveSidFn>(GetProcAddress(userenv.get(), "DeriveAppContainerSidFromAppContainerName"));
    if (create_profile == nullptr || derive_sid == nullptr) {
        err = "userenv.dll missing AppContainer entry points";
        return false;
    }
    PSID raw_sid = nullptr;
    HRESULT hr = create_profile(kAppContainerProfileName, kAppContainerDisplayName, kAppContainerDescription, nullptr,
                                0, &raw_sid);
    if (hr == HRESULT_FROM_WIN32(ERROR_ALREADY_EXISTS)) {
        raw_sid = nullptr;
        hr = derive_sid(kAppContainerProfileName, &raw_sid);
        if (FAILED(hr) || raw_sid == nullptr) {
            err = "DeriveAppContainerSidFromAppContainerName failed: HRESULT " + format_hresult(hr);
            return false;
        }
        out_sid.reset(raw_sid);
        return true;
    }
    if (FAILED(hr) || raw_sid == nullptr) {
        err = "CreateAppContainerProfile failed: HRESULT " + format_hresult(hr);
        return false;
    }
    out_sid.reset(raw_sid);
    return true;
}

inline DWORD grant_file_read_exec_to_sid(const fs::path& path, PSID sid) {
    std::wstring wpath = path.wstring();
    PACL old_dacl = nullptr;
    PSECURITY_DESCRIPTOR raw_sd = nullptr;
    DWORD rc = GetNamedSecurityInfoW(wpath.data(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr,
                                     &old_dacl, nullptr, &raw_sd);
    if (rc != ERROR_SUCCESS) return rc;
    WinLocalMem sd_guard(raw_sd);

    EXPLICIT_ACCESS_W ea{};
    ea.grfAccessPermissions = FILE_GENERIC_READ | FILE_GENERIC_EXECUTE;
    ea.grfAccessMode = GRANT_ACCESS;
    ea.grfInheritance = NO_INHERITANCE;
    BuildTrusteeWithSidW(&ea.Trustee, sid);

    PACL new_dacl = nullptr;
    rc = SetEntriesInAclW(1, &ea, old_dacl, &new_dacl);
    if (rc != ERROR_SUCCESS) return rc;
    WinLocalMem dacl_guard(new_dacl);

    return SetNamedSecurityInfoW(wpath.data(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, new_dacl,
                                 nullptr);
}

// Grant FILE_GENERIC_READ | FILE_GENERIC_EXECUTE to sid on ONLY the parser executable and an adjacent pdfium.dll
// (if present), never on parent directories.
inline bool grant_appcontainer_read_exec(const fs::path& binary, PSID sid, std::string& err) {
    std::vector<fs::path> targets{binary};
    std::error_code ec;
    const fs::path pdfium = binary.parent_path() / L"pdfium.dll";
    if (fs::is_regular_file(pdfium, ec)) targets.push_back(pdfium);

    static std::mutex acl_mu;
    static std::unordered_set<std::wstring> granted_files;
    std::lock_guard<std::mutex> lock(acl_mu);
    for (const fs::path& target : targets) {
        const fs::path clean = target.lexically_normal();
        const std::wstring key = clean.wstring();
        if (granted_files.contains(key)) continue;
        if (!fs::is_regular_file(clean, ec)) continue;
        const DWORD rc = grant_file_read_exec_to_sid(clean, sid);
        if (rc == ERROR_ACCESS_DENIED) {
            // System install directories (such as Program Files) already grant ALL APPLICATION PACKAGES read/execute.
            granted_files.insert(key);
            continue;
        }
        if (rc != ERROR_SUCCESS) {
            err = "grant AppContainer read/execute on " + clean.filename().string() + ": error " + std::to_string(rc);
            return false;
        }
        granted_files.insert(key);
    }
    return true;
}

inline JOBOBJECT_EXTENDED_LIMIT_INFORMATION default_sandbox_job_limits() {
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
    info.BasicLimitInformation.PerProcessUserTimeLimit.QuadPart = kSandboxJobCpuTime100ns;
    info.BasicLimitInformation.LimitFlags =
        JOB_OBJECT_LIMIT_PROCESS_TIME | JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_PROCESS_MEMORY |
        JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    info.BasicLimitInformation.ActiveProcessLimit = 1;
    info.ProcessMemoryLimit = kSandboxJobMemoryBytes;
    return info;
}

inline bool create_sandbox_job_object(WinHandle& out_job, std::string& err) {
    WinHandle job(CreateJobObjectW(nullptr, nullptr));
    if (!job.valid()) return fail_win32(err, "CreateJobObjectW");
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION info = default_sandbox_job_limits();
    if (!SetInformationJobObject(job.get(), JobObjectExtendedLimitInformation, &info, static_cast<DWORD>(sizeof info)))
        return fail_win32(err, "SetInformationJobObject(extended)");
    JOBOBJECT_BASIC_UI_RESTRICTIONS ui{};
    ui.UIRestrictionsClass = kSandboxJobUiLimits;
    if (!SetInformationJobObject(job.get(), JobObjectBasicUIRestrictions, &ui, static_cast<DWORD>(sizeof ui)))
        return fail_win32(err, "SetInformationJobObject(UI)");
    out_job = std::move(job);
    return true;
}

inline bool make_parse_pipe_win32(WinHandle& r, WinHandle& w, bool inherit_read) {
    SECURITY_ATTRIBUTES sa{static_cast<DWORD>(sizeof sa), nullptr, TRUE};
    HANDLE raw_r = nullptr;
    HANDLE raw_w = nullptr;
    if (!CreatePipe(&raw_r, &raw_w, &sa, 0)) return false;
    r.reset(raw_r);
    w.reset(raw_w);
    return SetHandleInformation(inherit_read ? w.get() : r.get(), HANDLE_FLAG_INHERIT, 0) != 0;
}

inline bool open_parse_pipes_win32(ParsePipesWin32& pipes, std::string& err) {
    if (!make_parse_pipe_win32(pipes.in_r, pipes.in_w, true) ||
        !make_parse_pipe_win32(pipes.out_r, pipes.out_w, false) ||
        !make_parse_pipe_win32(pipes.err_r, pipes.err_w, false)) {
        err = "cannot create pipes for tona-parse";
        return false;
    }
    return true;
}

inline bool create_appcontainer_process_win32(const AppContainerSpawnArgs& spec, PROCESS_INFORMATION& pi,
                                              std::string& err) {
    std::vector<std::string> argv{spec.binary.string()};
    argv.insert(argv.end(), spec.args.begin(), spec.args.end());
    std::wstring cmdline = parse_utf8_to_wide(install::join_win_cmdline(argv));
    const std::wstring app = spec.binary.wstring();
    std::wstring env = build_minimal_win_env_block(read_systemroot_env(), read_local_app_data_known_folder());

    SECURITY_CAPABILITIES sec_cap{};
    sec_cap.AppContainerSid = spec.ac_sid;
    HANDLE inherit_handles[3] = {spec.pipes.in_r.get(), spec.pipes.out_w.get(), spec.pipes.err_w.get()};
    ProcThreadAttrList attrs;
    if (!attrs.init(sec_cap, inherit_handles, err)) return false;

    STARTUPINFOEXW siex{};
    siex.StartupInfo.cb = static_cast<DWORD>(sizeof siex);
    siex.StartupInfo.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    siex.StartupInfo.wShowWindow = SW_HIDE;
    siex.StartupInfo.hStdInput = inherit_handles[0];
    siex.StartupInfo.hStdOutput = inherit_handles[1];
    siex.StartupInfo.hStdError = inherit_handles[2];
    siex.lpAttributeList = attrs.get();

    const DWORD flags = EXTENDED_STARTUPINFO_PRESENT | CREATE_SUSPENDED | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT;
    const BOOL ok = CreateProcessW(app.c_str(), cmdline.data(), nullptr, nullptr, TRUE, flags, env.data(), nullptr,
                                   &siex.StartupInfo, &pi);
    if (!ok) {
        err = "cannot start tona-parse: error " + std::to_string(GetLastError());
        return false;
    }
    return true;
}

inline bool attach_job_and_resume_win32(HANDLE job, HANDLE proc, WinHandle& thread, std::string& err) {
    if (!AssignProcessToJobObject(job, proc)) {
        const DWORD code = GetLastError();
        TerminateProcess(proc, 1);
        WaitForSingleObject(proc, 5000);
        return fail_win32(err, "AssignProcessToJobObject", code);
    }
    if (ResumeThread(thread.get()) == static_cast<DWORD>(-1)) {
        const DWORD code = GetLastError();
        TerminateJobObject(job, 1);
        TerminateProcess(proc, 1);
        WaitForSingleObject(proc, 5000);
        return fail_win32(err, "ResumeThread", code);
    }
    thread.reset();
    return true;
}

inline void write_all_win32(HANDLE h, const std::string& data) {
    size_t off = 0;
    while (off < data.size()) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(data.size() - off, 65536));
        DWORD written = 0;
        if (!WriteFile(h, data.data() + off, chunk, &written, nullptr) || written == 0) break;
        off += written;
    }
    CloseHandle(h);
}

inline void read_capped_win32(HANDLE h, size_t limit, ULONGLONG deadline_ms, std::string& out, bool& overflow,
                              bool& timed_out) {
    char buf[8192];
    while (true) {
        DWORD avail = 0;
        if (!PeekNamedPipe(h, nullptr, 0, nullptr, &avail, nullptr)) break;
        if (avail == 0) {
            if (GetTickCount64() >= deadline_ms) {
                timed_out = true;
                break;
            }
            Sleep(10);
            continue;
        }
        const DWORD want = std::min<DWORD>(avail, static_cast<DWORD>(sizeof buf));
        DWORD got = 0;
        if (!ReadFile(h, buf, want, &got, nullptr) || got == 0) break;
        if (out.size() + got > limit) {
            overflow = true;
            break;
        }
        out.append(buf, got);
    }
    CloseHandle(h);
}

inline void finish_parse_proc_win32(HANDLE job, HANDLE proc, ULONGLONG deadline_ms, ParseProcResult& res) {
    if (res.output_overflow || res.timed_out) {
        TerminateJobObject(job, 1);
        TerminateProcess(proc, 1);
        WaitForSingleObject(proc, 5000);
    } else {
        const ULONGLONG now = GetTickCount64();
        const DWORD rem = now < deadline_ms ? static_cast<DWORD>(deadline_ms - now) : 0;
        if (WaitForSingleObject(proc, rem) == WAIT_TIMEOUT) {
            res.timed_out = true;
            TerminateJobObject(job, 1);
            TerminateProcess(proc, 1);
            WaitForSingleObject(proc, 5000);
        }
    }
    DWORD code = 1;
    GetExitCodeProcess(proc, &code);
    res.exit_code = static_cast<int>(code);
}

inline bool run_parse_proc(const fs::path& binary, const std::vector<std::string>& args, const std::string& stdin_data,
                           ParseProcResult& res, std::string& err) {
    WinSid ac_sid;
    if (!ensure_appcontainer_sid(ac_sid, err)) return false;
    if (!grant_appcontainer_read_exec(binary, ac_sid.get(), err)) return false;
    WinHandle job;
    if (!create_sandbox_job_object(job, err)) return false;
    ParsePipesWin32 pipes;
    if (!open_parse_pipes_win32(pipes, err)) return false;

    PROCESS_INFORMATION pi{};
    const AppContainerSpawnArgs spec{binary, args, ac_sid.get(), pipes};
    const bool started = create_appcontainer_process_win32(spec, pi, err);
    pipes.close_child_ends();
    if (!started) return false;

    WinHandle proc(pi.hProcess);
    WinHandle thread(pi.hThread);
    if (!attach_job_and_resume_win32(job.get(), proc.get(), thread, err)) return false;

    const ULONGLONG deadline_ms = GetTickCount64() + static_cast<ULONGLONG>(kParseWallTimeoutMs);
    bool err_overflow = false;
    bool err_timeout = false;
    HANDLE in_w = pipes.in_w.release();
    HANDLE out_r = pipes.out_r.release();
    HANDLE err_r = pipes.err_r.release();
    std::thread writer([in_w, &stdin_data]() { write_all_win32(in_w, stdin_data); });
    std::thread err_reader([err_r, deadline_ms, &res, &err_overflow, &err_timeout]() {
        read_capped_win32(err_r, kMaxParseStderrBytes, deadline_ms, res.stderr_data, err_overflow, err_timeout);
    });
    read_capped_win32(out_r, kMaxParseOutputBytes, deadline_ms, res.stdout_data, res.output_overflow, res.timed_out);
    finish_parse_proc_win32(job.get(), proc.get(), deadline_ms, res);
    TerminateJobObject(job.get(), 1);
    proc.reset();
    job.reset();
    writer.join();
    err_reader.join();
    return true;
}

}  // namespace tona::client::detail

#endif
