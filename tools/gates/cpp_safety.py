# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""C++ safety gate: enforce recurring C++ invariants across engine/ and installer/.

Usage: cpp_safety.py [FILE...]  (default: tracked non-test C++/HIP/CUDA/ObjC++/Metal files in engine/ and installer/)

Rules (17 to 20, which also read tests: MSVC in cpp_safety_msvc.py and _winmacro.py, _info.py, _rangefor.py):
1. Backend snap_fits pos/tokens parity (engine/backends/, non-test):
   Every snap_fits* function definition must call snap_pos_ok(...), delegate to another snap_fits*(...),
   or validate both .tokens.size() and .pos inside its body.
2. No parent environment mutation on Windows (engine/ and installer/, non-test):
   Reject SetEnvironmentVariableA / SetEnvironmentVariableW / SetEnvironmentVariable calls; pass a
   child-only environment block to CreateProcess* instead.
3. Checked std::ifstream / std::fstream stream reads (engine/ and installer/, non-test):
   Whenever a function opens a local std::ifstream or std::fstream <var> and reads it via
   std::istreambuf_iterator<char>(<var>) or << <var>.rdbuf(), require a stream validity check
   (!<var>, <var>.is_open(), <var>.good(), <var>.fail(), <var>.bad(), if (<var>), or bool cast)
   in the enclosing scope.
4. Windows Ctrl+C wait guard in interactive client launchers (engine/client/, non-test):
   Any function calling WaitForSingleObject(..., INFINITE) on an interactive child process handle must bracket
   the wait with SetConsoleCtrlHandler(...) before and after the wait.
5. Safe JSON parsing and extraction in client and installer (engine/client/ and installer/, non-test):
   Reject 2-argument .value(key, default) / ->value(key, default) calls because nlohmann::json::value throws
   type_error when the key exists with a different JSON type (check contains/find and type before extracting), and
   reject direct nlohmann::json::parse(...) / json::parse(...) calls (use depth-limited tona::safe_json_parse or
   tona::safe_json_parse_or_throw instead).
6. Windows parser subprocess AppContainer sandbox guard (engine/client/commands/ocr_parse_proc*, non-test):
   Every CreateProcessW / CreateProcessA call in the parser launcher must use EXTENDED_STARTUPINFO_PRESENT and
   configure both PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES and PROC_THREAD_ATTRIBUTE_HANDLE_LIST via
   UpdateProcThreadAttribute so tona-parse.exe never launches outside its AppContainer sandbox.
7. GPU __device__ helper shared-memory return barrier guard (engine/backends/{hip,cuda}/, non-test .hip/.cu/.h/.hpp):
   Every __device__ helper that synchronizes with __syncthreads() or lds_sync() must capture any shared-memory
   value into a local variable and issue a trailing barrier before returning it.
9. Explicit lpApplicationName on CreateProcessA/W (engine/ and installer/, non-test):
   Reject CreateProcessA/CreateProcessW calls whose first argument is nullptr, NULL, or 0 (CWE-427).
10. Lane-divergent GPU SIMD/warp collectives (engine/backends/{hip,cuda,metal}/, non-test .metal/.hip/.cu/.h/.hpp):
    Reject simd_* and __shfl* collectives nested inside sub-warp lane guards (if or ternary with N < 32).
11. Lossless server JSON bodies (engine/server/, non-test): reject strict .dump() (invalid UTF-8 throws).
12. Owned chat parser state (engine/models/**/chat*, non-test): reject json/string reference members.
13. Terminal text (engine/client/, non-test): reject streaming json_str()/jstr() results without sanitize_terminal_text.
14. Per-slot recovery (engine/backends/, non-test): recover()/reset() must not loop over all slots without a reason.
"""

import re
import sys

from common import (
    EXCLUDED_PREFIXES,
    _scan_block_comment,
    _scan_line_comment,
    _scan_literal,
    fail_if_empty,
    gate_files,
    repo_root,
    report,
)
from cpp_safety_every import check_every_file
from cpp_safety_gpu import check_gpu_safety, needs_gpu_safety
from cpp_safety_json import check_json_safety
from cpp_safety_late import check_late_rules
from cpp_safety_parse import PARSE_PROC_PREFIX, check_parse_proc_sandbox, check_win_create_process_app

SCAN_SUFFIXES = (".h", ".hpp", ".c", ".cc", ".cpp", ".cu", ".hip", ".mm", ".metal")
SCAN_PREFIXES = ("engine/", "installer/")
BACKENDS_PREFIX = "engine/backends/"
CLIENT_PREFIX = "engine/client/"

PREPROC_LINE_RE = re.compile(r"^[ \t]*#[^\n]*", re.MULTILINE)
ACCESS_LABEL_RE = re.compile(r"^(?:public|private|protected)\s*:\s*")
NAMESPACE_OR_EXTERN_RE = re.compile(r"^(?:inline\s+)?namespace\b|^extern\b")
TEMPLATE_PREFIX_RE = re.compile(r"^template\s*<")
TYPE_DECL_RE = re.compile(r"^(?:class|struct)\b")
NON_FUNC_HEAD_RE = re.compile(r"^(?:enum|union|typedef|using|static_assert)\b")

SNAP_FITS_DEF_RE = re.compile(r"\bbool\s+(?:[A-Za-z_]\w*\s*::\s*)*(?P<name>snap_fits\w*)\s*\(")
SNAP_POS_OK_RE = re.compile(r"\bsnap_pos_ok\s*\(")
SNAP_FITS_CALL_RE = re.compile(r"(?:->|\.|::|\b)snap_fits\w*\s*\(")
TOKENS_SIZE_RE = re.compile(r"(?:->|\.)\s*tokens\s*\.\s*size\s*\(\s*\)")
POS_ACCESS_RE = re.compile(r"(?:->|\.)\s*pos\b")

SET_ENV_VAR_RE = re.compile(r"\bSetEnvironmentVariable[AW]?\s*\(")

ISTREAMBUF_READ_RE = re.compile(
    r"\b(?:std\s*::\s*)?istreambuf_iterator\s*<\s*char\s*>\s*[\(\{]\s*"
    r"(?P<var>[A-Za-z_]\w*)(?:\s*\.\s*rdbuf\s*\(\s*\))?\s*[\)\}]"
)
ISTREAMBUF_TEMP_RE = re.compile(
    r"\b(?:std\s*::\s*)?istreambuf_iterator\s*<\s*char\s*>\s*[\(\{]\s*(?:std\s*::\s*)?i?fstream\b"
)
RDBUF_READ_RE = re.compile(r"<<\s*(?P<var>[A-Za-z_]\w*)\s*\.\s*rdbuf\s*\(\s*\)")
RDBUF_TEMP_RE = re.compile(r"<<\s*(?:std\s*::\s*)?i?fstream\b[^;]*?\.\s*rdbuf\s*\(\s*\)")
IF_WHILE_RE = re.compile(r"\b(?:if|while)\s*\(")
IF_INIT_PREFIX_RE = re.compile(r"\b(?:if|while)\s*\(\s*$")

WAIT_SINGLE_RE = re.compile(r"\bWaitForSingleObject\s*\(")
PROC_HANDLE_RE = re.compile(
    r"(?:\.\s*hProcess\b|\b(?:h?process|proc(?:ess)?|child(?:_?proc)?)\b)",
    re.IGNORECASE,
)
NON_INTERACTIVE_SPAWN_RE = re.compile(r"\b(?:CREATE_NO_WINDOW|DETACHED_PROCESS|CREATE_NEW_CONSOLE)\b")
SET_CTRL_HANDLER_RE = re.compile(r"\bSetConsoleCtrlHandler\s*\(")


def _is_test_file(rel: str) -> bool:
    parts = rel.split("/")
    return "tests" in parts or "testing" in parts or parts[-1].startswith("test_")


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def strip_comments_and_strings(text: str) -> str:
    """Replace C++ comments and string/char literals with spaces while preserving line numbers."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        pair = text[i : i + 2]
        if pair == "//":
            i, repl = _scan_line_comment(text, i)
            out.append(repl)
        elif pair == "/*":
            i, repl = _scan_block_comment(text, i)
            out.append(repl)
        elif (end := _scan_literal(text, i)) != -1:
            out.append("\n" * text.count("\n", i, end) + " ")
            i = end
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _match_delim(text: str, start: int, opener: str, closer: str) -> int:
    """Return index of matching closer for opener at start, or -1."""
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _clean_header(raw: str) -> str:
    s = PREPROC_LINE_RE.sub("", raw).strip()
    while m := ACCESS_LABEL_RE.match(s):
        s = s[m.end() :].strip()
    return s


def _strip_template_prefix(header: str) -> str:
    s = header
    while m := TEMPLATE_PREFIX_RE.match(s):
        close = _match_delim(s, m.end() - 1, "<", ">")
        if close < 0:
            break
        s = s[close + 1 :].strip()
    return s


def _is_type_decl_header(header: str) -> bool:
    s = _strip_template_prefix(header)
    if not TYPE_DECL_RE.match(s):
        return False
    # A function returning a struct/class (`struct Foo bar()`) has a parameter list outside alignas(...).
    cleaned = re.sub(r"\balignas\s*\([^)]*\)", "", s)
    return "(" not in cleaned


def _is_ctor_member_brace_init(header: str, code: str, end_brace: int) -> bool:
    """Return True when `{...}` is a brace initializer inside a constructor member-initializer list."""
    close_paren = header.rfind(")")
    if close_paren < 0:
        return False
    after_paren = header[close_paren + 1 :]
    if not re.search(r"(?<!:):(?!:)", after_paren):
        return False
    rest = code[end_brace + 1 :].lstrip()
    return rest.startswith((",", "{"))


def _is_func_def_header(header: str) -> bool:
    s = _strip_template_prefix(header)
    return ")" in s and not NON_FUNC_HEAD_RE.match(s) and "=" not in s.split("(", 1)[0]


def _scan_container_funcs(code: str, lo: int, hi: int, out: list[tuple[int, int]]) -> None:
    """Collect (body_open_brace, body_close_brace) spans for all function definitions in [lo, hi)."""
    i, stmt_start, paren = lo, lo, 0
    while i < hi:
        ch = code[i]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == ";" and paren == 0:
            stmt_start = i + 1
        elif ch == "{" and paren == 0:
            end = _match_delim(code, i, "{", "}")
            if end < 0 or end >= hi:
                break
            header = _clean_header(code[stmt_start:i])
            if NAMESPACE_OR_EXTERN_RE.match(header) or _is_type_decl_header(header):
                _scan_container_funcs(code, i + 1, end, out)
            elif _is_ctor_member_brace_init(header, code, end):
                i = end + 1
                continue
            elif _is_func_def_header(header):
                out.append((i, end))
            i = stmt_start = end + 1
            continue
        i += 1


def _find_func_spans(code: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    _scan_container_funcs(code, 0, len(code), spans)
    return spans


def _enclosing_span(spans: list[tuple[int, int]], pos: int, fallback_end: int) -> tuple[int, int]:
    best: tuple[int, int] | None = None
    for lo, hi in spans:
        if lo <= pos <= hi and (best is None or (hi - lo) < (best[1] - best[0])):
            best = (lo, hi)
    return best if best is not None else (0, fallback_end)


def _find_enclosing_block(code: str, pos: int) -> tuple[int, int]:
    depth = 0
    for i in range(pos - 1, -1, -1):
        ch = code[i]
        if ch == "}":
            depth += 1
        elif ch == "{":
            if depth == 0:
                end = _match_delim(code, i, "{", "}")
                return (i, end if end >= 0 else len(code))
            depth -= 1
    return (0, len(code))


def _scan_snap_fits_body_brace(code: str, after_paren: int) -> int:
    """Scan qualifiers after a snap_fits parameter list and return opening '{' index, or -1 for declarations."""
    i, n = after_paren, len(code)
    while i < n:
        ch = code[i]
        if ch.isspace():
            i += 1
        elif ch == "{":
            return i
        elif ch in ";=":
            return -1
        elif ch == "(":
            close = _match_delim(code, i, "(", ")")
            if close < 0:
                return -1
            i = close + 1
        elif ch == "[":
            close = _match_delim(code, i, "[", "]")
            if close < 0:
                return -1
            i = close + 1
        elif ch.isalpha() or ch == "_":
            j = i
            while j < n and (code[j].isalnum() or code[j] == "_"):
                j += 1
            if code[i:j] not in ("const", "override", "final", "noexcept", "volatile"):
                return -1
            i = j
        else:
            return -1
    return -1


def _check_snap_fits(rel: str, code: str) -> list[str]:
    if not rel.startswith(BACKENDS_PREFIX) or "snap_fits" not in code:
        return []
    problems: list[str] = []
    for m in SNAP_FITS_DEF_RE.finditer(code):
        close_paren = _match_delim(code, m.end() - 1, "(", ")")
        if close_paren < 0:
            continue
        open_brace = _scan_snap_fits_body_brace(code, close_paren + 1)
        if open_brace < 0:
            continue
        close_brace = _match_delim(code, open_brace, "{", "}")
        if close_brace < 0:
            continue
        body = code[open_brace + 1 : close_brace]
        has_parity = (
            bool(SNAP_POS_OK_RE.search(body))
            or bool(SNAP_FITS_CALL_RE.search(body))
            or (bool(TOKENS_SIZE_RE.search(body)) and bool(POS_ACCESS_RE.search(body)))
        )
        if not has_parity:
            line = _line_of(code, m.start())
            problems.append(
                f"{rel}:{line}: {m.group('name')} does not validate token/pos parity "
                "(call backend::snap_pos_ok(...) or check both .tokens.size() and .pos)"
            )
    return problems


def _check_set_env_var(rel: str, code: str) -> list[str]:
    if "SetEnvironmentVariable" not in code:
        return []
    problems: list[str] = []
    for m in SET_ENV_VAR_RE.finditer(code):
        line = _line_of(code, m.start())
        problems.append(
            f"{rel}:{line}: SetEnvironmentVariable mutates parent process environment "
            "(pass a child-only environment block to CreateProcess* instead)"
        )
    return problems


def _has_if_cond_check(region: str, var: str) -> bool:
    cond_re = re.compile(rf"(?:^|[\(;]|&&|\|\||!)\s*{re.escape(var)}\s*(?:$|\)|&&|\|\|)")
    for m in IF_WHILE_RE.finditer(region):
        close = _match_delim(region, m.end() - 1, "(", ")")
        if close > m.end() and cond_re.search(region[m.end() : close]):
            return True
    return False


def _has_stream_check(code: str, decl_start: int, decl_end: int, scope_end: int, var: str) -> bool:
    """Return True when stream variable `var` has an open/validity check in its enclosing scope."""
    v = re.escape(var)
    region = code[decl_end:scope_end]
    if re.search(rf"!\s*\(?\s*{v}\b", region):
        return True
    if re.search(rf"\b{v}\s*\.\s*(?:is_open|good|fail|bad)\s*\(\s*\)", region):
        return True
    if re.search(rf"\b(?:static_cast\s*<\s*bool\s*>|bool)\s*\(\s*{v}\s*\)", region):
        return True
    if re.search(rf"\b{v}\s*\?", region):
        return True
    if _has_if_cond_check(region, var):
        return True
    # Handle C++17 `if (std::ifstream f(path); f)` where `if (` precedes the declaration.
    prefix = code[max(0, decl_start - 32) : decl_start]
    if IF_INIT_PREFIX_RE.search(prefix):
        open_idx = code.rfind("(", max(0, decl_start - 32), decl_start)
        close_idx = _match_delim(code, open_idx, "(", ")") if open_idx >= 0 else -1
        if close_idx > decl_end:
            cond = code[decl_end:close_idx]
            if re.search(rf";\s*!?\s*{v}\s*(?:$|&&|\|\|)", cond):
                return True
    return False


def _check_named_stream_reads(
    rel: str, code: str, funcs: list[tuple[int, int]], pattern: re.Pattern[str], via: str
) -> list[str]:
    problems: list[str] = []
    for m in pattern.finditer(code):
        var = m.group("var")
        read_pos = m.start()
        fn_start, fn_end = _enclosing_span(funcs, read_pos, len(code))
        decl_re = re.compile(rf"\b(?:std\s*::\s*)?i?fstream\s+{re.escape(var)}\s*(?:[\(\{{;=])")
        decls = list(decl_re.finditer(code, fn_start, read_pos))
        if not decls:
            continue
        decl = decls[-1]
        _, block_end = _find_enclosing_block(code, decl.start())
        if not _has_stream_check(code, decl.start(), decl.end(), min(block_end, fn_end), var):
            line = _line_of(code, read_pos)
            problems.append(
                f"{rel}:{line}: std::ifstream/fstream '{var}' read via {via} without stream check "
                f"(check !{var}, {var}.is_open(), {var}.good(), {var}.fail(), {var}.bad(), or if ({var}))"
            )
    return problems


def _check_ifstream_reads(rel: str, code: str, funcs: list[tuple[int, int]]) -> list[str]:
    has_iter = "istreambuf_iterator" in code
    has_rdbuf = "rdbuf" in code
    if not has_iter and not has_rdbuf:
        return []
    problems: list[str] = []
    if has_iter:
        for m in ISTREAMBUF_TEMP_RE.finditer(code):
            line = _line_of(code, m.start())
            problems.append(
                f"{rel}:{line}: unchecked temporary std::ifstream/fstream passed to std::istreambuf_iterator "
                "(open a named stream and check !f / f.is_open() before reading)"
            )
        problems.extend(_check_named_stream_reads(rel, code, funcs, ISTREAMBUF_READ_RE, "std::istreambuf_iterator"))
    if has_rdbuf:
        for m in RDBUF_TEMP_RE.finditer(code):
            line = _line_of(code, m.start())
            problems.append(
                f"{rel}:{line}: unchecked temporary std::ifstream/fstream read via << .rdbuf() "
                "(open a named stream and check !f / f.is_open() before reading)"
            )
        problems.extend(_check_named_stream_reads(rel, code, funcs, RDBUF_READ_RE, "<< .rdbuf()"))
    return problems


def _split_top_args(arg_text: str) -> list[str]:
    parts: list[str] = []
    depth, start = 0, 0
    for i, ch in enumerate(arg_text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(arg_text[start:i].strip())
            start = i + 1
    parts.append(arg_text[start:].strip())
    return parts


def _check_win_ctrl_wait(rel: str, code: str, funcs: list[tuple[int, int]]) -> list[str]:
    if not rel.startswith(CLIENT_PREFIX) or "WaitForSingleObject" not in code:
        return []
    problems: list[str] = []
    for m in WAIT_SINGLE_RE.finditer(code):
        close = _match_delim(code, m.end() - 1, "(", ")")
        if close < 0:
            continue
        args = _split_top_args(code[m.end() : close])
        if len(args) != 2 or args[1] != "INFINITE" or not PROC_HANDLE_RE.search(args[0]):
            continue
        fn_start, fn_end = _enclosing_span(funcs, m.start(), len(code))
        body = code[fn_start:fn_end]
        if NON_INTERACTIVE_SPAWN_RE.search(body):
            continue
        rel_start = m.start() - fn_start
        rel_end = close + 1 - fn_start
        has_guard = bool(SET_CTRL_HANDLER_RE.search(body[:rel_start])) and bool(
            SET_CTRL_HANDLER_RE.search(body[rel_end:])
        )
        if not has_guard:
            line = _line_of(code, m.start())
            problems.append(
                f"{rel}:{line}: WaitForSingleObject({args[0]}, INFINITE) without SetConsoleCtrlHandler guard "
                "(bracket interactive child waits with SetConsoleCtrlHandler(nullptr, TRUE/FALSE))"
            )
    return problems


def check_file(rel: str, source: str) -> list[str]:
    """Check one C++/GPU source file against all safety invariants."""
    if not rel.startswith(SCAN_PREFIXES) or rel.startswith(EXCLUDED_PREFIXES):
        return []
    problems = check_every_file(rel, source)  # tests are built with MSVC and on every platform too
    if _is_test_file(rel):
        return problems
    code = strip_comments_and_strings(source)
    problems.extend(_check_snap_fits(rel, code) + _check_set_env_var(rel, code))
    problems.extend(check_json_safety(rel, code, _match_delim, _split_top_args) + check_late_rules(rel, code, source))
    problems.extend(check_win_create_process_app(rel, code, _match_delim, _split_top_args))
    need_gpu = needs_gpu_safety(rel, code)
    need_funcs = (
        "istreambuf_iterator" in code
        or "rdbuf" in code
        or (rel.startswith(CLIENT_PREFIX) and "WaitForSingleObject" in code)
        or (rel.startswith(PARSE_PROC_PREFIX) and "CreateProcess" in code)
        or need_gpu
    )
    if need_funcs:
        funcs = _find_func_spans(code)
        problems.extend(_check_ifstream_reads(rel, code, funcs))
        problems.extend(_check_win_ctrl_wait(rel, code, funcs))
        problems.extend(check_parse_proc_sandbox(rel, code, funcs, _match_delim, _enclosing_span))
        if need_gpu:
            problems.extend(check_gpu_safety(rel, code, funcs, _split_top_args))
    return problems


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = repo_root()
    files, explicit = gate_files(args, SCAN_SUFFIXES)
    files = [f for f in files if f.startswith(SCAN_PREFIXES)]
    if not explicit:
        fail_if_empty(files, "cpp-safety")
    problems: list[str] = []
    for rel in files:
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        problems.extend(check_file(rel, text))
    hint = (
        "Validate token/pos parity in snap_fits, avoid SetEnvironmentVariable*, throwing json::value(key, default), "
        "direct json::parse(...), and null lpApplicationName in CreateProcess*, check std::ifstream/fstream state "
        "before istreambuf_iterator or << .rdbuf() reads, bracket interactive Windows child waits with "
        "SetConsoleCtrlHandler, launch tona-parse.exe inside its AppContainer sandbox, add a trailing barrier "
        "after reading shared memory in __device__ returns, and keep GPU collectives outside sub-warp lane guards."
    )
    return report("cpp-safety", problems, len(files), hint)


if __name__ == "__main__":
    sys.exit(main())
