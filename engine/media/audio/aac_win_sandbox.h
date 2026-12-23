// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Windows protections of the AAC helper process (used by aac_isolate_win.cpp only): a zero-capability
// AppContainer profile, a job object with limits derived from the wall-clock budget, and the creation of the
// suspended child with a handle list, mitigation policies; the job allows no second process.
// Sources: Microsoft Learn, "Job Objects", "CreateRestrictedToken" (why a restricted token alone is weaker),
// "UpdateProcThreadAttribute" (HANDLE_LIST, MITIGATION_POLICY, SECURITY_CAPABILITIES),
// "AppContainer Isolation".
#pragma once

#ifdef _WIN32

#include <string>
#include <utility>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

// Keep <windows.h> above the Win32 headers that need its types so clang-format does not reorder them.
#include <accctrl.h>
#include <aclapi.h>

#include "media/audio/aac_helper.h"
#include "media/audio/aac_isolate.h"

namespace tona::audio::isolate::win {

struct Handle {
    HANDLE h = nullptr;
    Handle() = default;
    explicit Handle(HANDLE v) : h(v) {}
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    Handle(Handle&& o) noexcept : h(std::exchange(o.h, nullptr)) {}
    Handle& operator=(Handle&& o) noexcept {
        if (this != &o) reset(std::exchange(o.h, nullptr));
        return *this;
    }
    ~Handle() { reset(); }
    bool valid() const { return h != nullptr && h != INVALID_HANDLE_VALUE; }
    HANDLE get() const { return h; }
    void reset(HANDLE v = nullptr) {
        if (valid()) CloseHandle(h);
        h = v;
    }
};

// Memory and CPU caps of the job. The memory cap is the Linux helper's address-space cap (aac_helper.h); the CPU time
// is the wall-clock budget: a helper that has used all of it is hung or looping, whatever the wall clock says.
struct Limits {
    SIZE_T memory_bytes = 0;
    LONGLONG cpu_100ns = 0;
};

inline Limits limits_for_job(const isolate::Limits& l) {
    constexpr LONGLONG kTicksPerMs = 10'000;  // 100 ns units
    return {static_cast<SIZE_T>(aac::SandboxLimits{}.address_space_bytes),
            static_cast<LONGLONG>(l.wall_ms) * kTicksPerMs};
}

inline Handle make_job(const Limits& lim) {
    Handle job(CreateJobObjectW(nullptr, nullptr));
    if (!job.valid()) return job;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
    info.BasicLimitInformation.PerProcessUserTimeLimit.QuadPart = lim.cpu_100ns;
    info.BasicLimitInformation.ActiveProcessLimit = 1;
    info.BasicLimitInformation.LimitFlags =
        JOB_OBJECT_LIMIT_PROCESS_TIME | JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_PROCESS_MEMORY |
        JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    info.ProcessMemoryLimit = lim.memory_bytes;
    JOBOBJECT_BASIC_UI_RESTRICTIONS ui{};
    ui.UIRestrictionsClass = JOB_OBJECT_UILIMIT_DESKTOP | JOB_OBJECT_UILIMIT_DISPLAYSETTINGS |
                             JOB_OBJECT_UILIMIT_EXITWINDOWS | JOB_OBJECT_UILIMIT_GLOBALATOMS |
                             JOB_OBJECT_UILIMIT_HANDLES | JOB_OBJECT_UILIMIT_READCLIPBOARD |
                             JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS | JOB_OBJECT_UILIMIT_WRITECLIPBOARD;
    if (!SetInformationJobObject(job.get(), JobObjectExtendedLimitInformation, &info, sizeof info) ||
        !SetInformationJobObject(job.get(), JobObjectBasicUIRestrictions, &ui, sizeof ui)) {
        job.reset();
    }
    return job;
}

// The AppContainer of the decoder: no capabilities. Its SID is derived from the profile name; the profile is created
// the first time and found again afterward.
class AppContainer {
public:
    AppContainer() = default;
    AppContainer(const AppContainer&) = delete;
    AppContainer& operator=(const AppContainer&) = delete;
    ~AppContainer() {
        if (sid_ != nullptr) FreeSid(sid_);
    }
    PSID sid() const { return sid_; }

    // Creates or finds the profile and lets it read and run `program`, and nothing else.
    bool open(const std::wstring& program) { return make_sid() && grant_read_execute(program); }

private:
    bool make_sid() {
        using CreateFn = HRESULT(WINAPI*)(PCWSTR, PCWSTR, PCWSTR, PSID_AND_ATTRIBUTES, DWORD, PSID*);
        using DeriveFn = HRESULT(WINAPI*)(PCWSTR, PSID*);
        HMODULE lib = LoadLibraryExW(L"userenv.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (lib == nullptr) return false;
        const auto create = reinterpret_cast<CreateFn>(GetProcAddress(lib, "CreateAppContainerProfile"));
        const auto derive =
            reinterpret_cast<DeriveFn>(GetProcAddress(lib, "DeriveAppContainerSidFromAppContainerName"));
        bool ok = false;
        if (create != nullptr && derive != nullptr) {
            HRESULT hr =
                create(kName, kName, L"Zero-capability AppContainer for the Tona AAC decoder", nullptr, 0, &sid_);
            if (hr == HRESULT_FROM_WIN32(ERROR_ALREADY_EXISTS)) {
                sid_ = nullptr;
                hr = derive(kName, &sid_);
            }
            ok = SUCCEEDED(hr) && sid_ != nullptr;
        }
        FreeLibrary(lib);
        return ok;
    }

    // Read and execute on the one program file; never on a folder. A system folder that already allows packages makes
    // the change fail with "access denied", which is fine: the program is readable then.
    bool grant_read_execute(const std::wstring& path) const {
        std::wstring p = path;
        PACL old_dacl = nullptr;
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (GetNamedSecurityInfoW(p.data(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, &old_dacl,
                                  nullptr, &sd) != ERROR_SUCCESS) {
            return false;
        }
        EXPLICIT_ACCESS_W ea{};
        ea.grfAccessPermissions = FILE_GENERIC_READ | FILE_GENERIC_EXECUTE;
        ea.grfAccessMode = GRANT_ACCESS;
        ea.grfInheritance = NO_INHERITANCE;
        BuildTrusteeWithSidW(&ea.Trustee, sid_);
        PACL new_dacl = nullptr;
        DWORD rc = SetEntriesInAclW(1, &ea, old_dacl, &new_dacl);
        if (rc == ERROR_SUCCESS) {
            rc = SetNamedSecurityInfoW(p.data(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, new_dacl,
                                       nullptr);
        }
        if (new_dacl != nullptr) LocalFree(new_dacl);
        LocalFree(sd);
        return rc == ERROR_SUCCESS || rc == ERROR_ACCESS_DENIED;
    }

    static constexpr const wchar_t* kName = L"Tona.AacDecode.Sandbox";
    PSID sid_ = nullptr;
};

struct Stdio {
    HANDLE in;
    HANDLE out;
    HANDLE err;
};

// Mitigations fixed at creation (Microsoft Learn, UpdateProcThreadAttribute): no dynamic code, no extension points,
// no remote or low-integrity images, strict handle checks, heap termination on corruption. Win32k lockdown is not
// set: with it the helper's imports (ole32 loads user32) fail to initialize, STATUS_DLL_INIT_FAILED, measured on
// Windows 10 and 11 with the real Media Foundation helper. The job's UI limits stand in for it.
inline DWORD64 mitigation_policy() {
    return PROCESS_CREATION_MITIGATION_POLICY_PROHIBIT_DYNAMIC_CODE_ALWAYS_ON |
           PROCESS_CREATION_MITIGATION_POLICY_EXTENSION_POINT_DISABLE_ALWAYS_ON |
           PROCESS_CREATION_MITIGATION_POLICY_IMAGE_LOAD_NO_REMOTE_ALWAYS_ON |
           PROCESS_CREATION_MITIGATION_POLICY_IMAGE_LOAD_NO_LOW_LABEL_ALWAYS_ON |
           PROCESS_CREATION_MITIGATION_POLICY_STRICT_HANDLE_CHECKS_ALWAYS_ON |
           PROCESS_CREATION_MITIGATION_POLICY_HEAP_TERMINATE_ALWAYS_ON;
}

// A clean environment: the Windows folder and the per-user data folder. Windows refuses to start an AppContainer
// process whose environment block has no LOCALAPPDATA (CreateProcess fails with ERROR_ENVVAR_NOT_FOUND, measured on
// Windows 11): it rewrites the variable for the container. The folder name is not a secret and the container cannot
// open it.
inline std::wstring clean_environment() {
    std::wstring block;
    for (const wchar_t* name : {L"SystemRoot", L"LOCALAPPDATA"}) {
        wchar_t value[MAX_PATH];
        const DWORD n = GetEnvironmentVariableW(name, value, MAX_PATH);
        if (n == 0 || n >= MAX_PATH) continue;
        block += std::wstring(name) + L"=" + value;
        block += L'\0';
    }
    block += L'\0';
    return block;
}

// Starts the helper suspended, as the AppContainer, with exactly the three handles in `io`. The caller puts it in
// the job and resumes it.
inline bool spawn_confined(const std::wstring& program, std::wstring cmd, const AppContainer& ac, const Stdio& io,
                           PROCESS_INFORMATION& pi) {
    SECURITY_CAPABILITIES caps{};
    caps.AppContainerSid = ac.sid();
    HANDLE handles[3] = {io.in, io.out, io.err};
    DWORD64 mitigation = mitigation_policy();
    // No child-process attribute: the job's one-process limit already forbids children, and with the attribute
    // set the helper fails to start (STATUS_DLL_INIT_FAILED, measured on Windows 11).
    constexpr DWORD kAttributes = 3;
    SIZE_T bytes = 0;
    InitializeProcThreadAttributeList(nullptr, kAttributes, 0, &bytes);
    std::vector<char> storage(bytes);
    auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
    if (!InitializeProcThreadAttributeList(list, kAttributes, 0, &bytes)) return false;
    const bool set = UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, &caps, sizeof caps,
                                               nullptr, nullptr) &&
                     UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles, sizeof handles,
                                               nullptr, nullptr) &&
                     UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY, &mitigation,
                                               sizeof mitigation, nullptr, nullptr);
    bool started = false;
    if (set) {
        STARTUPINFOEXW si{};
        si.StartupInfo.cb = static_cast<DWORD>(sizeof si);
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        si.StartupInfo.hStdInput = io.in;
        si.StartupInfo.hStdOutput = io.out;
        si.StartupInfo.hStdError = io.err;
        si.lpAttributeList = list;
        std::wstring env = clean_environment();
        wchar_t windir[MAX_PATH];
        const UINT wn = GetSystemDirectoryW(windir, MAX_PATH);
        const DWORD flags =
            EXTENDED_STARTUPINFO_PRESENT | CREATE_SUSPENDED | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT;
        started = CreateProcessW(program.c_str(), cmd.data(), nullptr, nullptr, TRUE, flags, env.data(),
                                 (wn > 0 && wn < MAX_PATH) ? windir : nullptr, &si.StartupInfo, &pi) != 0;
    }
    DeleteProcThreadAttributeList(list);
    return started;
}

}  // namespace tona::audio::isolate::win

#endif
