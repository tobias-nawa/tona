#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Check what a Windows release program imports (the counterpart of release_needed.py for Linux).

    dumpbin /dependents tona-server.exe | python3 -I scripts/release_imports.py tona-server.exe
    dumpbin /dependents transcribe.dll | python3 -I scripts/release_imports.py --allow-vcredist-crt transcribe.dll

Every DLL the program imports (also delay-loaded) must be a Windows system DLL, nvcuda.dll (the NVIDIA display
driver), amdhip64_7.dll (the AMD Radeon display driver HIP 7.x runtime), vcomp140.dll (OpenMP of the Visual C++
Redistributable, which `tona.exe` installs from Microsoft when it is missing: installer/core/win/vcredist.h), a DLL
shipped next to the programs in RELEASE_DLLS (pinned pdfium.dll for tona-parse.exe and transcribe.dll + CPU ggml*.dll
for speech-to-text), or a per-variant DLL passed via `--allow-dll` (such as libomp.dll for windows-x86_64-hip).
Prebuilt third-party transcribe/ggml DLLs dynamically link the same Visual C++ Redistributable CRT (msvcp140.dll,
vcruntime140.dll, vcruntime140_1.dll) and opt in via `--allow-vcredist-crt`, while Tona's own /MT executables continue
to refuse those DLLs. Anything else would be a file the release does not ship, and the program would not start on a
clean Windows: the build fails.
"""

import re
import sys

# DLLs the release ships next to the programs (the file names as dumpbin prints them, lower case). Nothing from
# NVIDIA, AMD, or Microsoft's Visual C++ runtime ships; a name goes here only after the license is cleared
# (docs/contribute/licenses.md).
RELEASE_DLLS: frozenset[str] = frozenset(
    {
        "pdfium.dll",
        "transcribe.dll",
        "ggml.dll",
        "ggml-base.dll",
        "ggml-cpu-alderlake.dll",
        "ggml-cpu-cannonlake.dll",
        "ggml-cpu-cascadelake.dll",
        "ggml-cpu-haswell.dll",
        "ggml-cpu-icelake.dll",
        "ggml-cpu-sandybridge.dll",
        "ggml-cpu-skylakex.dll",
        "ggml-cpu-sse42.dll",
        "ggml-cpu-x64.dll",
    }
)

# Not part of Windows itself, but present where Tona can run (GPU display driver) or installed by tona (VC++ Redist)
EXTERNAL_OK = frozenset({"nvcuda.dll", "amdhip64_7.dll", "vcomp140.dll"})

# C/C++ runtime DLLs installed by the same Microsoft Visual C++ Redistributable as vcomp140.dll. Allowed only for
# prebuilt third-party runtime DLLs (--allow-vcredist-crt), never for Tona's own /MT executables.
VCREDIST_CRT_DLLS = frozenset({"msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"})

# The system DLLs the programs may use. api-ms-win-* and ext-ms-win-* are API sets of Windows.
SYSTEM_DLLS = frozenset(
    {
        "kernel32.dll", "kernelbase.dll", "ntdll.dll", "user32.dll", "gdi32.dll", "advapi32.dll", "shell32.dll",
        "ole32.dll", "oleaut32.dll", "ws2_32.dll", "mswsock.dll", "crypt32.dll", "bcrypt.dll", "ncrypt.dll",
        "secur32.dll", "rpcrt4.dll", "iphlpapi.dll", "psapi.dll", "userenv.dll", "shlwapi.dll", "version.dll",
        "winmm.dll", "wintrust.dll", "setupapi.dll", "cfgmgr32.dll", "dbghelp.dll", "comdlg32.dll", "imm32.dll",
        "dnsapi.dll", "wldap32.dll", "normaliz.dll", "msvcrt.dll", "ucrtbase.dll", "sechost.dll",
    }
)  # fmt: skip

DLL_LINE = re.compile(r"^\s*([A-Za-z0-9_.+-]+\.dll)\s*$", re.IGNORECASE)


def imported_dlls(dumpbin_output: str) -> list[str]:
    """The DLL names in the output of `dumpbin /dependents`, lower case, in order, without repeats."""
    seen: list[str] = []
    for line in dumpbin_output.splitlines():
        match = DLL_LINE.match(line)
        if match and match.group(1).lower() not in seen:
            seen.append(match.group(1).lower())
    return seen


def is_allowed(name: str, extra: frozenset[str] = frozenset(), *, allow_vcredist_crt: bool = False) -> bool:
    return (
        name in SYSTEM_DLLS
        or name in EXTERNAL_OK
        or name in RELEASE_DLLS
        or name in extra
        or (allow_vcredist_crt and name in VCREDIST_CRT_DLLS)
        or name.startswith(("api-ms-win-", "ext-ms-win-"))
    )


def refused(dumpbin_output: str, extra: frozenset[str] = frozenset(), *, allow_vcredist_crt: bool = False) -> list[str]:
    return [
        name
        for name in imported_dlls(dumpbin_output)
        if not is_allowed(name, extra, allow_vcredist_crt=allow_vcredist_crt)
    ]


def main(argv: list[str]) -> int:
    program = "the program"
    extra: set[str] = set()
    allow_vcredist_crt = False
    i = 1
    while i < len(argv):
        if argv[i] == "--allow-dll" and i + 1 < len(argv):
            extra.add(argv[i + 1].lower())
            i += 2
        elif argv[i] == "--allow-vcredist-crt":
            allow_vcredist_crt = True
            i += 1
        else:
            program = argv[i]
            i += 1
    text = sys.stdin.read()
    names = imported_dlls(text)
    if not names:
        print(f"release_imports: no DLL found in the dumpbin output for {program}", file=sys.stderr)
        return 1
    bad = refused(text, frozenset(extra), allow_vcredist_crt=allow_vcredist_crt)
    if bad:
        print(f"release_imports: {program} imports files the release does not ship: {', '.join(bad)}", file=sys.stderr)
        return 1
    print(f"release_imports: {program}: {len(names)} imports, all system, driver or runtime DLLs")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
