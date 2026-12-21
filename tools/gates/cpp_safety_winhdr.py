# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Rule 16 of tools/gates/cpp_safety.py: Windows SDK headers that use the types of <windows.h> come after it.

clang-format sorts the includes of one block by name, so `<tlhelp32.h>` lands before `<windows.h>` unless a blank
line or a comment splits the block. MSVC and clang then fail on Windows only ("unknown type name 'HANDLE'"), which
no Linux or macOS build shows.
"""

import re

# Headers of the Windows SDK that do not include <windows.h> themselves but use its types (HANDLE, DWORD, SIZE_T).
NEEDS_WINDOWS_H = (
    "aclapi.h",
    "dbghelp.h",
    "iphlpapi.h",
    "psapi.h",
    "sddl.h",
    "shellapi.h",
    "shlobj.h",
    "tlhelp32.h",
    "userenv.h",
    "winhttp.h",
    "wininet.h",
    "winioctl.h",
    "wtsapi32.h",
)
_INCLUDE = re.compile(r"^[ \t]*#[ \t]*include[ \t]*<([^>]+)>", re.MULTILINE)


def check_win_header_order(rel: str, source: str) -> list[str]:
    """Each include of a header in NEEDS_WINDOWS_H must follow an include of <windows.h> in the same file."""
    problems: list[str] = []
    seen_windows = False
    for m in _INCLUDE.finditer(source):
        name = m.group(1).strip().lower()
        if name == "windows.h":
            seen_windows = True
        elif name in NEEDS_WINDOWS_H and not seen_windows:
            line = source.count("\n", 0, m.start()) + 1
            problems.append(
                f"{rel}:{line}: <{m.group(1)}> before <windows.h> (it needs the Windows types; put <windows.h> "
                "first and split the block with a blank line so clang-format keeps the order)"
            )
    return problems
