// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Windows process execution and lifecycle helpers declared in core/sys.h.
#include <algorithm>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "base/stop_event.h"
#include "core/sys.h"

#ifdef _WIN32
#include <windows.h>

// tlhelp32.h needs the types of windows.h, so it stays in its own block after it
#include <tlhelp32.h>

#include <cctype>
#include <cwchar>
#include <filesystem>
#endif

namespace tona::install {

namespace {

char16_t ascii_upper16(char16_t c) { return (c >= u'a' && c <= u'z') ? static_cast<char16_t>(c - u'a' + u'A') : c; }

struct AsciiCaseInsensitiveLess16 {
    bool operator()(const std::u16string& a, const std::u16string& b) const {
        const size_t n = std::min(a.size(), b.size());
        for (size_t i = 0; i < n; i++) {
            const char16_t ca = ascii_upper16(a[i]);
            const char16_t cb = ascii_upper16(b[i]);
            if (ca != cb) return ca < cb;
        }
        return a.size() < b.size();
    }
};

bool has_nul16(const std::u16string& s) { return s.contains(u'\0'); }

bool valid_override_kv16(const std::u16string& k, const std::u16string& v) {
    return !k.empty() && !k.contains(u'=') && !has_nul16(k) && !has_nul16(v);
}

size_t find_env_sep(const std::u16string& entry) {
    if (entry.empty() || has_nul16(entry)) return std::u16string::npos;
    // Preserve Windows hidden per-drive entries such as "=C:=C:\path" while skipping malformed "=value".
    const size_t eq = entry.find(u'=', entry[0] == u'=' ? 1 : 0);
    return (eq == std::u16string::npos || eq == 0) ? std::u16string::npos : eq;
}

}  // namespace

std::vector<char16_t> build_win_utf16_env_block(
    const std::vector<std::u16string>& existing,
    const std::vector<std::pair<std::u16string, std::u16string>>& overrides) {
    std::map<std::u16string, std::u16string, AsciiCaseInsensitiveLess16> entries;
    for (const std::u16string& entry : existing) {
        const size_t eq = find_env_sep(entry);
        if (eq == std::u16string::npos) continue;
        const std::u16string k = entry.substr(0, eq);
        entries.erase(k);
        entries.emplace(k, entry.substr(eq + 1));
    }
    for (const auto& [k, v] : overrides) {
        if (!valid_override_kv16(k, v)) continue;
        entries.erase(k);
        entries.emplace(k, v);
    }
    std::vector<char16_t> block;
    for (const auto& [k, v] : entries) {
        block.insert(block.end(), k.begin(), k.end());
        block.push_back(u'=');
        block.insert(block.end(), v.begin(), v.end());
        block.push_back(u'\0');
    }
    if (block.empty()) block.push_back(u'\0');
    block.push_back(u'\0');
    return block;
}

#ifdef _WIN32

namespace {

std::wstring wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::u16string wide16(const std::string& s) {
    const std::wstring w = wide(s);
    return std::u16string(w.begin(), w.end());
}

std::vector<char16_t> build_child_win_env(const std::vector<std::pair<std::string, std::string>>& env) {
    static_assert(sizeof(wchar_t) == sizeof(char16_t));
    std::vector<std::u16string> existing;
    if (LPWCH raw = GetEnvironmentStringsW()) {
        for (const wchar_t* p = raw; *p != L'\0';) {
            const size_t len = std::wcslen(p);
            existing.emplace_back(reinterpret_cast<const char16_t*>(p), len);
            p += len + 1;
        }
        FreeEnvironmentStringsW(raw);
    }
    std::vector<std::pair<std::u16string, std::u16string>> overrides;
    overrides.reserve(env.size() + 1);
    for (const auto& [name, value] : env) overrides.emplace_back(wide16(name), wide16(value));
    // Defense-in-depth against CWE-427: prevent cmd.exe and NeedCurrentDirectoryForExePath from searching CWD first.
    overrides.emplace_back(u"NoDefaultCurrentDirectoryInExePath", u"1");
    return build_win_utf16_env_block(existing, overrides);
}

std::string narrow(const std::wstring& w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

std::optional<std::wstring> win_system_exe_w(const std::wstring& name) {
    if (name.empty() || name.find_first_of(L"\\/:") != std::wstring::npos) return std::nullopt;
    wchar_t buf[MAX_PATH];
    const UINT n = GetSystemDirectoryW(buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return std::nullopt;
    std::wstring path(buf, n);
    if (!path.empty() && path.back() != L'\\') path.push_back(L'\\');
    path += name;
    return path;
}

std::optional<std::wstring> resolve_win_app(const std::string& prog) {
    if (prog.empty()) return std::nullopt;
    std::error_code ec;
    if (prog.find_first_of("/\\:") != std::string::npos) {
        const std::filesystem::path p(wide(prog));
        if (std::filesystem::is_regular_file(p, ec)) return p.wstring();
        if (p.extension().empty()) {
            std::filesystem::path p_exe = p;
            p_exe += L".exe";
            if (std::filesystem::is_regular_file(p_exe, ec)) return p_exe.wstring();
        }
        return std::nullopt;
    }
    const std::optional<std::string> found = which(prog);
    if (!found) return std::nullopt;
    const std::wstring wfound = wide(*found);
    return std::filesystem::is_regular_file(wfound, ec) ? std::optional<std::wstring>(wfound) : std::nullopt;
}

void feed_chunk(const char* buf, DWORD n, RunResult& r, std::string& line,
                const std::function<void(const std::string&)>& on_line) {
    for (DWORD i = 0; i < n; i++) {
        const char c = buf[i];
        r.out.push_back(c);
        if (c != '\n' && c != '\r') {
            line.push_back(c);
            continue;
        }
        if (on_line && !line.empty()) on_line(line);
        line.clear();
    }
}

RunResult run_win_cmdline(const std::wstring& app, const std::string& cmdline,
                          const std::function<void(const std::string&)>& on_line) {
    RunResult r;
    if (app.empty()) return r;
    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return r;
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOW si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr, si.hStdError = wr, si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    std::wstring wline = wide(cmdline);
    std::vector<char16_t> env_block = build_child_win_env({});
    PROCESS_INFORMATION pi{};
    const bool ok = CreateProcessW(app.c_str(), wline.data(), nullptr, nullptr, TRUE,
                                   CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT, env_block.data(), nullptr, &si, &pi);
    CloseHandle(wr);
    if (!ok) return CloseHandle(rd), r;
    std::string line;
    char buf[4096];
    for (DWORD n = 0; ReadFile(rd, buf, sizeof buf, &n, nullptr) && n > 0;) feed_chunk(buf, n, r, line, on_line);
    if (on_line && !line.empty()) on_line(line);
    CloseHandle(rd);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread), CloseHandle(pi.hProcess);
    r.status = static_cast<int>(code);
    return r;
}

HANDLE open_inheritable(const std::wstring& path, DWORD access, DWORD disposition) {
    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    return CreateFileW(path.c_str(), access, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, disposition,
                       FILE_ATTRIBUTE_NORMAL, nullptr);
}

struct DetachedSpec {
    const std::wstring& app;
    std::wstring& line;
    HANDLE in = nullptr;
    HANDLE log = nullptr;
    LPVOID env_block = nullptr;
};

// Creates the process with only `handles` inherited (the caller reads a pipe until it closes: a server that held the
// pipe would keep the caller waiting for as long as it runs). Outside the caller's job when the job allows it.
bool create_detached(const DetachedSpec& spec, PROCESS_INFORMATION& pi) {
    if (spec.app.empty()) return false;
    HANDLE handles[2] = {spec.in, spec.log};
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    std::vector<char> storage(size);
    auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
    if (!InitializeProcThreadAttributeList(list, 1, 0, &size)) return false;
    UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles, sizeof handles, nullptr, nullptr);
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof si;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = spec.in, si.StartupInfo.hStdOutput = spec.log, si.StartupInfo.hStdError = spec.log;
    si.lpAttributeList = list;
    DWORD base = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | EXTENDED_STARTUPINFO_PRESENT;
    if (spec.env_block != nullptr) base |= CREATE_UNICODE_ENVIRONMENT;
    bool ok = CreateProcessW(spec.app.c_str(), spec.line.data(), nullptr, nullptr, TRUE,
                             base | CREATE_BREAKAWAY_FROM_JOB, spec.env_block, nullptr, &si.StartupInfo, &pi) != 0;
    if (!ok)  // a job that forbids breakaway: the process stays in it, which is what the job asked for
        ok = CreateProcessW(spec.app.c_str(), spec.line.data(), nullptr, nullptr, TRUE, base, spec.env_block, nullptr,
                            &si.StartupInfo, &pi) != 0;
    DeleteProcThreadAttributeList(list);
    return ok;
}

uint32_t spawn_detached_cmdline(const std::wstring& app, const std::string& cmdline,
                                const std::vector<std::pair<std::string, std::string>>& env,
                                const std::string& log_file) {
    if (app.empty() || cmdline.empty()) return 0;
    const bool nul_log = log_file == "NUL";
    std::error_code ec;
    if (!nul_log) std::filesystem::create_directories(std::filesystem::path(log_file).parent_path(), ec);
    HANDLE log = open_inheritable(wide(log_file), nul_log ? GENERIC_WRITE : FILE_APPEND_DATA,
                                  nul_log ? OPEN_EXISTING : OPEN_ALWAYS);
    HANDLE in = open_inheritable(L"NUL", GENERIC_READ, OPEN_EXISTING);
    if (log == INVALID_HANDLE_VALUE || in == INVALID_HANDLE_VALUE) {
        if (log != INVALID_HANDLE_VALUE) CloseHandle(log);
        if (in != INVALID_HANDLE_VALUE) CloseHandle(in);
        return 0;
    }
    std::vector<char16_t> env_block = build_child_win_env(env);
    std::wstring line = wide(cmdline);
    PROCESS_INFORMATION pi{};
    const bool ok = create_detached({app, line, in, log, env_block.data()}, pi);
    CloseHandle(log), CloseHandle(in);
    if (!ok) return 0;
    CloseHandle(pi.hThread), CloseHandle(pi.hProcess);
    return pi.dwProcessId;
}

}  // namespace

std::optional<std::string> win_system_exe(const std::string& name) {
    const std::optional<std::wstring> wpath = win_system_exe_w(wide(name));
    return wpath ? std::optional<std::string>(narrow(*wpath)) : std::nullopt;
}

RunResult run_process(const std::vector<std::string>& argv, const std::function<void(const std::string&)>& on_line) {
    if (argv.empty()) return {};
    const std::optional<std::wstring> app = resolve_win_app(argv[0]);
    if (!app) return {};
    return run_win_cmdline(*app, join_win_cmdline(argv), on_line);
}

RunResult run(const std::string& cmd, const std::function<void(const std::string&)>& on_line) {
    const std::optional<std::wstring> cmd_exe = win_system_exe_w(L"cmd.exe");
    if (!cmd_exe) return {};
    return run_win_cmdline(*cmd_exe, format_cmd_run_cmdline(cmd, narrow(*cmd_exe)), on_line);
}

uint32_t spawn_detached(const std::vector<std::string>& argv,
                        const std::vector<std::pair<std::string, std::string>>& env, const std::string& log_file) {
    if (argv.empty()) return 0;
    const std::optional<std::wstring> app = resolve_win_app(argv[0]);
    if (!app) return 0;
    return spawn_detached_cmdline(*app, join_win_cmdline(argv), env, log_file);
}

uint32_t spawn_cmd_detached(const std::string& script) {
    if (script.empty()) return 0;
    const std::optional<std::wstring> cmd_exe = win_system_exe_w(L"cmd.exe");
    if (!cmd_exe) return 0;
    return spawn_detached_cmdline(*cmd_exe, format_cmd_detached_cmdline(script, narrow(*cmd_exe)), {}, "NUL");
}

bool process_alive(uint32_t pid) {
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return false;
    DWORD code = 0;
    const bool alive = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
    CloseHandle(h);
    return alive;
}

std::string process_name(uint32_t pid) {
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return {};
    wchar_t buf[32768];
    DWORD n = static_cast<DWORD>(std::size(buf));
    std::string name;
    if (QueryFullProcessImageNameW(h, 0, buf, &n))
        name = narrow(std::filesystem::path(std::wstring(buf, n)).filename().wstring());
    CloseHandle(h);
    return name;
}

uint32_t current_pid() { return GetCurrentProcessId(); }

std::string process_path(uint32_t pid) {
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return {};
    wchar_t buf[32768];
    DWORD n = static_cast<DWORD>(std::size(buf));
    std::string path;
    if (QueryFullProcessImageNameW(h, 0, buf, &n)) path = narrow(std::wstring(buf, n));
    CloseHandle(h);
    return path;
}

std::vector<uint32_t> process_ids_named(const std::string& exe_file) {
    std::vector<uint32_t> pids;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return pids;
    PROCESSENTRY32W pe{};
    pe.dwSize = sizeof pe;
    for (BOOL ok = Process32FirstW(snap, &pe); ok; ok = Process32NextW(snap, &pe)) {
        const std::string name = narrow(pe.szExeFile);
        if (name.size() == exe_file.size() &&
            std::equal(name.begin(), name.end(), exe_file.begin(), [](char a, char b) {
                return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
            }))
            pids.push_back(pe.th32ProcessID);
    }
    CloseHandle(snap);
    return pids;
}

bool terminate_process(uint32_t pid, int wait_ms) {
    HANDLE h = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, pid);
    if (!h) return !process_alive(pid);
    // The supervisor of the server is asked first, so that the server ends the way a SIGTERM ends it on Linux (it
    // writes the expert profile and the queued prompt checkpoints); any other process is ended at once, as before
    if (base::request_stop(pid) &&
        WaitForSingleObject(h, static_cast<DWORD>(std::min(wait_ms, base::kAskedStopWaitMs))) == WAIT_OBJECT_0) {
        CloseHandle(h);
        return true;
    }
    TerminateProcess(h, 1);
    const bool gone = WaitForSingleObject(h, static_cast<DWORD>(wait_ms)) == WAIT_OBJECT_0;
    CloseHandle(h);
    return gone;
}

#endif

}  // namespace tona::install
