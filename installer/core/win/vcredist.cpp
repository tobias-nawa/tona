// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/win/vcredist.h"

#ifdef _WIN32
#include <windows.h>
#endif

#include <filesystem>
#include <format>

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
                const RunResult r =
                    run("powershell -NoProfile -ExecutionPolicy Bypass -File " + shell_arg(native_path(script)), out);
                std::error_code ec;
                fs::remove(script, ec);
                if (r.status != 0)
                    out("Failed: the Visual C++ runtime was not installed (status " + std::to_string(r.status) + ")");
                return r.status;
            }};
}

}  // namespace tona::install
