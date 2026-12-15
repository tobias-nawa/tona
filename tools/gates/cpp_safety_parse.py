# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Windows CreateProcess safety rules (Rules 6 and 9) for tools/gates/cpp_safety.py."""

import re
from collections.abc import Callable

PARSE_PROC_PREFIX = "engine/client/commands/ocr_parse_proc"
WIN_CREATE_PROCESS_PREFIXES = ("engine/client/", "installer/")
CREATE_PROCESS_RE = re.compile(r"\b(CreateProcess[AW]?)\s*\(")
EXTENDED_STARTUPINFO_PRESENT_RE = re.compile(r"\bEXTENDED_STARTUPINFO_PRESENT\b")
UPDATE_ATTR_CALL_RE = re.compile(r"\bUpdateProcThreadAttribute\s*\(")
ATTR_SEC_CAP_RE = re.compile(r"\bPROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES\b")
ATTR_HANDLE_LIST_RE = re.compile(r"\bPROC_THREAD_ATTRIBUTE_HANDLE_LIST\b")

NULL_LITERAL_RE = re.compile(r"^(?:nullptr|NULL|0(?:[uUlL]*|[xX]0+[uUlL]*)?)$")
NULL_BRANCH_RE = re.compile(r"\?\s*(?:nullptr|NULL)\s*:|:\s*(?:nullptr|NULL)\b")
CPP_CAST_RE = re.compile(r"^(?:static_cast|reinterpret_cast)\s*<[^>]+>\s*\((.*)\)$", re.DOTALL)
C_CAST_RE = re.compile(r"^\(\s*[A-Za-z_][\w\s:*]*\)\s*(.+)$", re.DOTALL)

REQUIRED_FILE_ATTRS = (
    ("UpdateProcThreadAttribute", UPDATE_ATTR_CALL_RE),
    ("PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES", ATTR_SEC_CAP_RE),
    ("PROC_THREAD_ATTRIBUTE_HANDLE_LIST", ATTR_HANDLE_LIST_RE),
)


def _unwrap_app_expr(expr: str, match_delim: Callable[[str, int, str, str], int]) -> str:
    """Strip surrounding casts and balanced outer parentheses from an lpApplicationName expression."""
    s = expr.strip()
    while True:
        if (m := CPP_CAST_RE.match(s)) or (m := C_CAST_RE.match(s)):
            s = m.group(1).strip()
        elif s.startswith("(") and match_delim(s, 0, "(", ")") == len(s) - 1:
            s = s[1:-1].strip()
        else:
            return s


def check_win_create_process_app(
    rel: str,
    code: str,
    match_delim: Callable[[str, int, str, str], int],
    split_top_args: Callable[[str], list[str]],
) -> list[str]:
    """Reject CreateProcessA/CreateProcessW calls with a null lpApplicationName in engine/client/ and installer/."""
    if not rel.startswith(WIN_CREATE_PROCESS_PREFIXES) or "CreateProcess" not in code:
        return []
    problems: list[str] = []
    for m in CREATE_PROCESS_RE.finditer(code):
        close = match_delim(code, m.end() - 1, "(", ")")
        if close < 0:
            continue
        args = split_top_args(code[m.end() : close])
        first = _unwrap_app_expr(args[0], match_delim)
        if NULL_LITERAL_RE.match(first) or NULL_BRANCH_RE.search(first):
            line = code.count("\n", 0, m.start()) + 1
            call = m.group(1)
            problems.append(
                f"{rel}:{line}: {call}(...) passes null lpApplicationName ({args[0].strip()}); "
                "resolve an explicit executable path (e.g. GetSystemDirectoryW/A + cmd.exe or which()) "
                "to prevent Windows CWD binary hijacking (CWE-427)"
            )
    return problems


def check_parse_proc_sandbox(
    rel: str,
    code: str,
    funcs: list[tuple[int, int]],
    match_delim: Callable[[str, int, str, str], int],
    enclosing_span: Callable[[list[tuple[int, int]], int, int], tuple[int, int]],
) -> list[str]:
    """Require AppContainer startup flags and proc-thread attributes on CreateProcess* in ocr_parse_proc*."""
    if not rel.startswith(PARSE_PROC_PREFIX) or "CreateProcess" not in code:
        return []
    file_missing = [name for name, pat in REQUIRED_FILE_ATTRS if not pat.search(code)]
    problems: list[str] = []
    for m in CREATE_PROCESS_RE.finditer(code):
        close = match_delim(code, m.end() - 1, "(", ")")
        call_end = close + 1 if close >= 0 else m.end()
        fn_start, fn_end = enclosing_span(funcs, m.start(), len(code))
        fn_prefix = code[fn_start : min(call_end, fn_end)]
        missing = ["EXTENDED_STARTUPINFO_PRESENT"] if not EXTENDED_STARTUPINFO_PRESENT_RE.search(fn_prefix) else []
        missing.extend(file_missing)
        if missing:
            line = code.count("\n", 0, m.start()) + 1
            call = m.group(1)
            problems.append(
                f"{rel}:{line}: {call}(...) in parser launcher missing AppContainer sandbox requirement(s): "
                f"{', '.join(missing)} (use EXTENDED_STARTUPINFO_PRESENT with UpdateProcThreadAttribute for "
                "PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES and PROC_THREAD_ATTRIBUTE_HANDLE_LIST)"
            )
    return problems
