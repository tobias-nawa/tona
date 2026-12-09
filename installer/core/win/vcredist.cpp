// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/win/vcredist.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <cstdlib>
#include <filesystem>
#include <format>
#include <vector>

#include "core/release_steps.h"
#include "core/sys.h"

namespace fs = std::filesystem;

namespace tona::install {

bool vc_runtime_present() {
#ifdef _WIN32
    // System32 only: a vcomp140.dll that lies next to some program or on PATH would not be Microsoft's
    HMODULE m = LoadLibraryExW(L"vcomp140.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (m) FreeLibrary(m);
    return m != nullptr;
#else
    return true;
#endif
}

std::string windows_powershell_exe(const std::string& system_root) {
    std::string root = system_root.empty() ? std::string("C:\\Windows") : system_root;
    while (!root.empty() && (root.back() == '\\' || root.back() == '/')) root.pop_back();
    if (root.empty()) root = "C:\\Windows";
    return root + "\\System32\\WindowsPowerShell\\v1.0\\powershell.exe";
}

namespace {

std::string ps_single_quote(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (const char c : s) {
        if (c == '\'') out.push_back('\'');
        out.push_back(c);
    }
    return out;
}

#ifdef _WIN32
std::wstring utf8_to_wide_vc(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::string system_root_dir() {
    wchar_t buf[MAX_PATH] = {};
    const UINT n = GetSystemWindowsDirectoryW(buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        const int u8 = WideCharToMultiByte(CP_UTF8, 0, buf, static_cast<int>(n), nullptr, 0, nullptr, nullptr);
        if (u8 > 0) {
            std::string out(static_cast<size_t>(u8), '\0');
            WideCharToMultiByte(CP_UTF8, 0, buf, static_cast<int>(n), out.data(), u8, nullptr, nullptr);
            return out;
        }
    }
    const char* env_root = std::getenv("SystemRoot");
    return env_root ? std::string(env_root) : std::string("C:\\Windows");
}

void feed_pipe_chunk(const char* buf, DWORD n, std::string& line, const LineFn& on_line) {
    for (DWORD i = 0; i < n; i++) {
        const char c = buf[i];
        if (c != '\n' && c != '\r') {
            line.push_back(c);
            continue;
        }
        if (on_line && !line.empty()) on_line(line);
        line.clear();
    }
}

int run_powershell_direct(const std::string& script_path, const LineFn& on_line) {
    const std::string exe = windows_powershell_exe(system_root_dir());
    const std::vector<std::string> argv = {exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script_path};
    const std::wstring exe_w = utf8_to_wide_vc(exe);
    std::wstring cmdline_w = utf8_to_wide_vc(join_win_cmdline(argv));

    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return -1;
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOW si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr;
    si.hStdError = wr;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessW(exe_w.c_str(), cmdline_w.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr,
                                   nullptr, &si, &pi);
    CloseHandle(wr);
    if (!ok) {
        CloseHandle(rd);
        return -1;
    }
    std::string line;
    char buf[4096];
    for (DWORD n = 0; ReadFile(rd, buf, sizeof buf, &n, nullptr) && n > 0;) feed_pipe_chunk(buf, n, line, on_line);
    if (on_line && !line.empty()) on_line(line);
    CloseHandle(rd);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(code);
}
#else
int run_powershell_direct(const std::string& /*script_path*/, const LineFn& /*on_line*/) { return -1; }
#endif

}  // namespace

std::string vcredist_script(const std::string& file) {
    return std::format(
        "$ErrorActionPreference = 'Stop'\n"
        "$f = '{1}'\n"
        "Invoke-WebRequest -UseBasicParsing -Uri '{0}' -OutFile $f\n"
        "$s = Get-AuthenticodeSignature -FilePath $f\n"
        "if ($s.Status -ne 'Valid' -or $s.SignerCertificate.Subject -notmatch "
        "'(?:^|,\\s*)O=Microsoft Corporation(?:,|$)') {{\n"
        "  Remove-Item -Force $f\n"
        "  throw 'vc_redist.x64.exe has no valid Microsoft signature; nothing was run'\n"
        "}}\n"
        "$p = Start-Process -FilePath $f -ArgumentList '/install', '/quiet', '/norestart' -Wait -PassThru\n"
        "Remove-Item -Force $f\n"
        "if ($p.ExitCode -ne 0 -and $p.ExitCode -ne 3010) {{ throw \"vc_redist.x64.exe exited $($p.ExitCode)\" }}\n",
        kVcRedistUrl, ps_single_quote(file));
}

Step vcredist_step(const Target& t) {
    const std::string script = t.root + "/staging/vcredist.ps1";
    const std::string exe = t.root + "/staging/vc_redist.x64.exe";
    return {"Install the Microsoft Visual C++ runtime (Tona needs vcomp140.dll)",
            std::string("(downloads vc_redist.x64.exe from ") + kVcRedistUrl +
                ", runs it only with a valid Microsoft signature; Windows asks for administrator rights)",
            vc_runtime_present(), [script, exe](const LineFn& out) {
                const std::string err = write_atomic(script, vcredist_script(native_path(exe)), 0644);
                if (!err.empty()) {
                    out("Failed: " + err);
                    return 1;
                }
                const int status = run_powershell_direct(native_path(script), out);
                std::error_code ec;
                fs::remove(script, ec);
                if (status != 0)
                    out("Failed: the Visual C++ runtime was not installed (status " + std::to_string(status) + ")");
                return status;
            }};
}

}  // namespace tona::install
