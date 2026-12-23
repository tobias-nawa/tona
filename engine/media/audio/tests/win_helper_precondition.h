// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// When a test that needs the real Media Foundation helper may skip on Windows, and when it must fail. The helper's
// libraries (ole32 pulls in user32) start only in a signed-in desktop session, as the document reader's do; a
// service session or an ssh login has none. A skip names one reason that Windows itself reports, never a guess from the
// helper's exit code, so a broken sandbox in a session that has a desktop still turns the test red.
#pragma once

#ifdef _WIN32

#include <cstdio>
#include <string>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace tona::audio::test {

// True when this process runs on the interactive window station WinSta0 (Microsoft Learn, GetUserObjectInformation:
// UOI_NAME). Services and ssh sessions run on another one.
inline bool has_desktop_session() {
    wchar_t name[64] = {};
    DWORD needed = 0;
    if (!GetUserObjectInformationW(GetProcessWindowStation(), UOI_NAME, name, sizeof name, &needed)) return false;
    return std::wstring(name) == L"WinSta0";
}

// True when Windows has no AAC decoder transform (N editions without the Media Feature Pack).
inline bool lacks_aac_decoder() {
    wchar_t dir[MAX_PATH];
    const UINT n = GetSystemDirectoryW(dir, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return true;
    const std::wstring dll = std::wstring(dir) + L"\\msauddecmft.dll";
    return GetFileAttributesW(dll.c_str()) == INVALID_FILE_ATTRIBUTES;
}

// Returns true when the test must go on. Prints the one reason when it may skip; a missing helper elsewhere is a
// failure for the caller to report.
inline bool helper_test_may_run() {
    if (lacks_aac_decoder()) {
        std::fprintf(stderr, "skipped: this Windows has no AAC decoder (N edition without the Media Feature Pack)\n");
        return false;
    }
    if (!has_desktop_session()) {
        std::fprintf(stderr, "skipped: this session has no desktop (window station is not WinSta0)\n");
        return false;
    }
    return true;
}

}  // namespace tona::audio::test

#endif
