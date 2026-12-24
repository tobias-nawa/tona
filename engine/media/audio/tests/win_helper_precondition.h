// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// When a test that needs the real Media Foundation helper may skip on Windows, and when it must fail. Only a Windows
// without an AAC decoder skips. A session without a signed-in desktop (service, ssh, CI) does not: the server gives the
// helper's container access to the window station and desktop it runs on (aac_win_desktop.h), so the helper decodes
// there, and a helper that cannot start turns the test red.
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
    return true;
}

}  // namespace tona::audio::test

#endif
