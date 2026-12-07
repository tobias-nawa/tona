#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Check what a Windows release program imports (the counterpart of release_needed.py for Linux).

    dumpbin /dependents tona-server.exe | python3 -I scripts/release_imports.py tona-server.exe

Every DLL the program imports (also delay-loaded) must be a Windows system DLL, nvcuda.dll (the NVIDIA display
driver) or vcomp140.dll (OpenMP of the Visual C++ Redistributable, which `tona.exe` installs from Microsoft when it
is missing: installer/core/vcredist.h). Anything else would be a file the release does not ship, and the program
would not start on a clean Windows: the build fails. A DLL the release ships next to the programs is listed in
RELEASE_DLLS, the one place of the hook (docs/maintain/release.md, "Windows runtime files"); it is empty.
"""

import re
import sys

# DLLs the release ships next to the programs (the file names as dumpbin prints them, lower case). Nothing from
# NVIDIA or Microsoft's Visual C++ runtime ships; a name goes here only after the licence is cleared
# (docs/contribute/licenses.md).
RELEASE_DLLS: frozenset[str] = frozenset()

# Not part of Windows itself, but present where Tona can run (driver) or installed by tona (VC++ Redistributable)
EXTERNAL_OK = frozenset({"nvcuda.dll", "vcomp140.dll"})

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


def is_allowed(name: str) -> bool:
    return (
        name in SYSTEM_DLLS
        or name in EXTERNAL_OK
        or name in RELEASE_DLLS
        or name.startswith(("api-ms-win-", "ext-ms-win-"))
    )


def refused(dumpbin_output: str) -> list[str]:
    return [name for name in imported_dlls(dumpbin_output) if not is_allowed(name)]


def main(argv: list[str]) -> int:
    program = argv[1] if len(argv) > 1 else "the program"
    text = sys.stdin.read()
    names = imported_dlls(text)
    if not names:
        print(f"release_imports: no DLL found in the dumpbin output for {program}", file=sys.stderr)
        return 1
    bad = refused(text)
    if bad:
        print(f"release_imports: {program} imports files the release does not ship: {', '.join(bad)}", file=sys.stderr)
        return 1
    print(f"release_imports: {program}: {len(names)} imports, all system, driver or runtime DLLs")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
