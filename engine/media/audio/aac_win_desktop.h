// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The window station and desktop the AAC helper starts on (used by aac_isolate_win.cpp only). The helper imports user32
// through ole32; user32 attaches to the process's window station and desktop while the loader initializes the DLLs, and
// the AppContainer token must be allowed on both, or the helper ends with STATUS_DLL_INIT_FAILED (0xC0000142). The
// interactive desktop of a signed-in user allows ALL APPLICATION PACKAGES; the window station and desktop of a service,
// of an ssh session or of a CI job do not. There the container SID alone gets the two smallest rights that let user32
// start, only where it is missing (measured on Windows 11: station READATTRIBUTES or ACCESSGLOBALATOMS with desktop
// READOBJECTS or CREATEWINDOW; either one without the other fails).
// What the entry allows a hostile helper: to read the station's color attributes and to read the object list of that
// desktop. No clipboard (WINSTA_ACCESSCLIPBOARD), no atoms (ACCESSGLOBALATOMS), no screen contents (READSCREEN), no
// windows of other programs (the job's UI limits forbid handles to them anyway), no hooks, no input.
// Sources: Microsoft Learn, "Window Station Security and Access Rights", "Desktop Security and Access Rights",
// "GetEffectiveRightsFromAcl".
#pragma once

#ifdef _WIN32

#include <string>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

// After <windows.h> (included by the sandbox header).
#include <sddl.h>

#include "media/audio/aac_win_sandbox.h"

namespace tona::audio::isolate::win {

inline constexpr DWORD kStationRights = WINSTA_READATTRIBUTES;
inline constexpr DWORD kDesktopRights = DESKTOP_READOBJECTS;

// True when `sid` or ALL APPLICATION PACKAGES (which every AppContainer token holds) has `need` in the DACL of
// `object`.
inline bool allows(HANDLE object, PSID sid, DWORD need) {
    PACL dacl = nullptr;
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (GetSecurityInfo(object, SE_WINDOW_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, &dacl, nullptr, &sd) !=
        ERROR_SUCCESS) {
        return false;
    }
    bool ok = dacl == nullptr;  // no DACL: everybody has every right
    PSID all_packages = nullptr;
    ConvertStringSidToSidW(L"S-1-15-2-1", &all_packages);
    for (PSID s : {sid, all_packages}) {
        if (ok || s == nullptr) continue;
        TRUSTEE_W t{};
        BuildTrusteeWithSidW(&t, s);
        ACCESS_MASK mask = 0;
        ok = GetEffectiveRightsFromAclW(dacl, &t, &mask) == ERROR_SUCCESS && (mask & need) == need;
    }
    if (all_packages != nullptr) LocalFree(all_packages);
    LocalFree(sd);
    return ok;
}

// Adds one allow entry for `sid` to the DACL of `object`; the other entries stay.
inline bool grant(HANDLE object, PSID sid, DWORD rights) {
    PACL old_dacl = nullptr;
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (GetSecurityInfo(object, SE_WINDOW_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, &old_dacl, nullptr,
                        &sd) != ERROR_SUCCESS) {
        return false;
    }
    EXPLICIT_ACCESS_W ea{};
    ea.grfAccessPermissions = rights;
    ea.grfAccessMode = GRANT_ACCESS;
    ea.grfInheritance = NO_INHERITANCE;
    BuildTrusteeWithSidW(&ea.Trustee, sid);
    PACL new_dacl = nullptr;
    DWORD rc = SetEntriesInAclW(1, &ea, old_dacl, &new_dacl);
    if (rc == ERROR_SUCCESS)
        rc = SetSecurityInfo(object, SE_WINDOW_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, new_dacl, nullptr);
    if (new_dacl != nullptr) LocalFree(new_dacl);
    LocalFree(sd);
    return rc == ERROR_SUCCESS;
}

// Makes sure the container may use the window station and desktop this thread runs on, which the helper inherits (a
// started process without lpDesktop gets those of its parent; measured: naming them in lpDesktop fails the same start).
// False when the access lists cannot be changed: the helper cannot start here.
inline bool allow_container_on_desktop(const AppContainer& ac) {
    HWINSTA station = GetProcessWindowStation();
    HDESK desktop = GetThreadDesktop(GetCurrentThreadId());
    if (station == nullptr || desktop == nullptr) return false;
    if (!allows(station, ac.sid(), kStationRights) && !grant(station, ac.sid(), kStationRights)) return false;
    return allows(desktop, ac.sid(), kDesktopRights) || grant(desktop, ac.sid(), kDesktopRights);
}

// The statuses a process ends with when it cannot start because of what it imports (Microsoft Learn, NTSTATUS values):
// a DLL not found (the helper runs without PATH, so a DLL only PATH names is not found), access denied to one, an entry
// point missing, a bad image, and user32 unable to attach to the window station or desktop.
inline constexpr DWORD kStatusDllInitFailed = 0xC0000142;
inline constexpr DWORD kLoaderFailures[] = {0xC0000135, 0xC0000022, 0xC0000139, 0xC000007B, kStatusDllInitFailed};

inline constexpr bool is_loader_failure(DWORD exit_code) {
    for (const DWORD status : kLoaderFailures) {
        if (exit_code == status) return true;
    }
    return false;
}

// Whether this exit code switches the helper off for the rest of the process: only a user32 that cannot attach (a
// property of the session), and only while no helper has ever worked here. Afterwards the code is a hostile helper's
// chosen exit or a moment of exhausted desktop heap, and fails that one file only. The other loader failures end in
// milliseconds, so remembering them saves nothing.
inline constexpr bool remember_no_helper(DWORD exit_code, bool helper_worked) {
    return exit_code == kStatusDllInitFailed && !helper_worked;
}

}  // namespace tona::audio::isolate::win

#endif
