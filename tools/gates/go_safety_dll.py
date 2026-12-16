# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""System32-pinned Windows DLL loading rule (Rule 12) for tools/gates/go_safety.py."""

import re
from collections.abc import Callable

PARSE_PREFIX = "app/parse/"

UNSAFE_DLL_CALL_RE = re.compile(r"(?<!\.)\b((?:syscall|windows)\.(?:NewLazyDLL|LoadDLL|MustLoadDLL|LoadLibrary))\s*\(")


def _is_parse_kernel32_bootstrap(
    rel: str,
    code: str,
    strings: list[tuple[int, int, str]],
    arg_span: tuple[int, int],
) -> bool:
    """Allow syscall.LoadLibrary("kernel32.dll") inside app/parse/ to bootstrap LoadLibraryExW."""
    if not rel.startswith(PARSE_PREFIX):
        return False
    open_idx, close_idx = arg_span
    if code[open_idx + 1 : close_idx].strip():
        return False
    lits = [val for _, off, val in strings if open_idx < off < close_idx]
    return len(lits) == 1 and lits[0].lower() == "kernel32.dll"


def check_windows_dll_load(
    rel: str,
    code: str,
    strings: list[tuple[int, int, str]],
    find_matching_delim: Callable[[str, int, str, str], int],
) -> list[str]:
    """Reject Windows DLL loads that search the application directory or CWD (CWE-427)."""
    if "DLL" not in code and "LoadLibrary" not in code:
        return []
    problems: list[str] = []
    for m in UNSAFE_DLL_CALL_RE.finditer(code):
        call = m.group(1)
        open_idx = m.end() - 1
        close_idx = find_matching_delim(code, open_idx, "(", ")")
        if call == "syscall.LoadLibrary" and _is_parse_kernel32_bootstrap(rel, code, strings, (open_idx, close_idx)):
            continue
        line = code.count("\n", 0, m.start()) + 1
        if rel.startswith(PARSE_PREFIX):
            hint = "load from System32 via LoadLibraryExW with LOAD_LIBRARY_SEARCH_SYSTEM32 instead"
        else:
            hint = "use windows.NewLazySystemDLL(...) instead"
        problems.append(
            f"{rel}:{line}: unsafe Windows DLL load {call}(...) searches app directory/CWD (CWE-427); {hint}"
        )
    return problems
