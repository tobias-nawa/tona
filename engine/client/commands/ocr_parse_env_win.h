// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The per-user data folder for the environment block of the AppContainer child of tona-parse (ocr_parse_proc_win.h).
#pragma once

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <string>

namespace tona::client::detail {

// The folder from the known-folder API, not from the environment (which the caller may have changed). Both DLLs are
// loaded from System32 at run time, so the program needs no extra import library.
inline std::wstring known_folder_local_app_data() {
    using KnownFolderFn = HRESULT(WINAPI*)(const GUID&, DWORD, HANDLE, PWSTR*);
    using FreeFn = void(WINAPI*)(LPVOID);
    // FOLDERID_LocalAppData (shlobj_core.h)
    static const GUID kLocalAppData = {0xF1B32785, 0x6FBA, 0x4FCF, {0x9D, 0x55, 0x7B, 0x8E, 0x7F, 0x15, 0x70, 0x91}};
    const HMODULE shell = LoadLibraryExW(L"shell32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    const HMODULE ole = LoadLibraryExW(L"ole32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    std::wstring out;
    if (shell != nullptr && ole != nullptr) {
        const auto get = reinterpret_cast<KnownFolderFn>(GetProcAddress(shell, "SHGetKnownFolderPath"));
        const auto release = reinterpret_cast<FreeFn>(GetProcAddress(ole, "CoTaskMemFree"));
        PWSTR path = nullptr;
        if (get != nullptr && release != nullptr) {
            if (SUCCEEDED(get(kLocalAppData, 0, nullptr, &path)) && path != nullptr) out = path;
            if (path != nullptr) release(path);
        }
    }
    if (shell != nullptr) FreeLibrary(shell);
    if (ole != nullptr) FreeLibrary(ole);
    return out;
}

// The known folder; where the API has no answer (a session without a loaded user profile, such as a service or an ssh
// logon: error 3), the variable of the process. Empty when neither exists.
inline std::wstring read_local_app_data_known_folder() {
    std::wstring folder = known_folder_local_app_data();
    if (!folder.empty()) return folder;
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", nullptr, 0);
    if (n == 0) return {};
    folder.assign(n, L'\0');
    const DWORD got = GetEnvironmentVariableW(L"LOCALAPPDATA", folder.data(), n);
    if (got == 0 || got >= n) return {};
    folder.resize(got);
    return folder;
}

}  // namespace tona::client::detail

#endif
