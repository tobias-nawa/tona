// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/win/user_path.h"

#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <string_view>
#include <vector>

#include "core/shell_path.h"
#include "core/sys.h"

namespace tona::install {

namespace {

std::string key_of(std::string_view entry) {
    while (!entry.empty() && (entry.back() == '\\' || entry.back() == '/')) entry.remove_suffix(1);
    std::string k(entry);
    std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::replace(k.begin(), k.end(), '/', '\\');
    return k;
}

std::vector<std::string> split(const std::string& value) {
    std::vector<std::string> out;
    size_t from = 0;
    while (true) {
        const size_t semi = value.find(';', from);
        out.push_back(value.substr(from, semi == std::string::npos ? std::string::npos : semi - from));
        if (semi == std::string::npos) return out;
        from = semi + 1;
    }
}

std::string join(const std::vector<std::string>& entries) {
    std::string out;
    for (size_t i = 0; i < entries.size(); i++) out += (i ? ";" : "") + entries[i];
    return out;
}

}  // namespace

std::string path_value_with(const std::string& value, const std::string& dir) {
    const std::string want = key_of(dir);
    std::vector<std::string> entries = split(value);
    if (std::any_of(entries.begin(), entries.end(), [&](const std::string& e) { return key_of(e) == want; }))
        return value;
    if (value.empty()) return dir;
    return value.ends_with(';') ? value + dir : value + ";" + dir;
}

std::string path_value_without(const std::string& value, const std::string& dir) {
    const std::string want = key_of(dir);
    std::vector<std::string> entries = split(value);
    const size_t before = entries.size();
    entries.erase(
        std::remove_if(entries.begin(), entries.end(), [&](const std::string& e) { return key_of(e) == want; }),
        entries.end());
    return entries.size() == before ? value : join(entries);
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

// The value as stored, with %variables unexpanded; empty when there is none
std::string read_path(HKEY key) {
    DWORD type = 0, bytes = 0;
    if (RegQueryValueExW(key, L"Path", nullptr, &type, nullptr, &bytes) != ERROR_SUCCESS || bytes < sizeof(wchar_t))
        return {};
    std::wstring w(bytes / sizeof(wchar_t), L'\0');
    if (RegQueryValueExW(key, L"Path", nullptr, &type, reinterpret_cast<BYTE*>(w.data()), &bytes) != ERROR_SUCCESS)
        return {};
    while (!w.empty() && w.back() == L'\0') w.pop_back();
    return narrow(w);
}

}  // namespace

std::string update_registry(bool add, const std::string& dir, bool& changed) {
    changed = false;
    HKEY key = nullptr;
    if (RegCreateKeyExW(HKEY_CURRENT_USER, L"Environment", 0, nullptr, 0, KEY_QUERY_VALUE | KEY_SET_VALUE, nullptr,
                        &key, nullptr) != ERROR_SUCCESS)
        return "cannot open HKCU\\Environment";
    const std::string old = read_path(key);
    const std::string next = add ? path_value_with(old, dir) : path_value_without(old, dir);
    std::string err;
    if (next != old) {
        const std::wstring w = wide(next);
        if (RegSetValueExW(key, L"Path", 0, REG_EXPAND_SZ, reinterpret_cast<const BYTE*>(w.c_str()),
                           static_cast<DWORD>((w.size() + 1) * sizeof(wchar_t))) != ERROR_SUCCESS) {
            err = "cannot write the user PATH";
        } else {
            changed = true;
            DWORD_PTR ignored = 0;
            SendMessageTimeoutW(HWND_BROADCAST, WM_SETTINGCHANGE, 0, reinterpret_cast<LPARAM>(L"Environment"),
                                SMTO_ABORTIFHUNG, 2000, &ignored);
        }
    }
    RegCloseKey(key);
    return err;
}

#else

std::string update_registry(bool, const std::string&, bool& changed) {
    changed = false;
    return "the user PATH is a Windows setting";
}

#endif

namespace {

// The test seam: with TONA_USER_PATH_FILE set, the "user PATH" is the text of that file, so that no test reads or
// writes the registry of the machine it runs on
std::string update_file(const std::string& file, bool add, const std::string& dir, bool& changed) {
    std::string old;
    {
        std::ifstream in(file, std::ios::binary);
        std::getline(in, old);
    }
    const std::string next = add ? path_value_with(old, dir) : path_value_without(old, dir);
    changed = next != old;
    if (!changed) return "";
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out << next << "\n";
    return out ? "" : file + ": cannot write";
}

}  // namespace

std::string update_user_path(bool add, const std::string& dir, bool& changed) {
    changed = false;
    if (const char* file = std::getenv("TONA_USER_PATH_FILE"); file && *file)
        return update_file(file, add, dir, changed);
    return update_registry(add, dir, changed);
}

std::string user_path_label(const std::string& dir) { return "Add " + native_path(dir) + " to your user PATH"; }

std::string user_path_note() { return "changes the value Path of your user account; tona uninstall removes it"; }

std::vector<std::string> user_path_advice(const std::string& dir, const std::string& path_env, bool modify_path) {
    if (on_path(path_env, dir)) return {};
    if (modify_path) return {"✓ added to your user PATH, open a new terminal"};
    return {native_path(dir) + " is not in your PATH. Add it: Settings, System, About, Advanced system settings,",
            "  Environment Variables, then the user variable Path"};
}

Step user_path_step(const std::string& dir, const std::string& path_env) {
    const std::string shown = native_path(dir);
    return {"Command tona: add " + shown + " to your user PATH",
            "(the value Path of HKCU\\Environment; open a new terminal afterwards)", on_path(path_env, dir),
            [shown](const LineFn& out) {
                bool changed = false;
                const std::string err = update_user_path(true, shown, changed);
                out(!err.empty() ? "Skipped the user PATH: " + err
                    : changed    ? "added " + shown + " to your user PATH"
                                 : shown + " is on your user PATH already");
                return 0;  // a PATH that cannot be written is no failure of the installation
            }};
}

void remove_from_user_path(const std::string& dir, const LineFn& out) {
    bool changed = false;
    const std::string err = update_user_path(false, native_path(dir), changed);
    if (!err.empty() && err != "the user PATH is a Windows setting") out("Skipped the user PATH: " + err);
    if (changed) out("removed the folder of tona from your user PATH");
}

}  // namespace tona::install
