# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Go safety gate: enforce HTTP body read deadlines, escaped SQL LIKE queries, and coalesced SQLite SUM.

Usage: go_safety.py [FILE...]  (no arguments: all tracked non-test Go files under app/internal/)

Rules:
1. HTTP body read deadline (app/internal/server/*.go, non-test):
   Raw json.NewDecoder(...) or io.ReadAll(...) reading r.Body (directly or via LimitReader /
   MaxBytesReader) must be guarded by httpx.WithReadDeadline in the enclosing function, or use
   httpx.ReadJSON / httpx.ReadOptionalJSON / readJSON instead.
2. SQL LIKE escape (app/internal/**/*.go, non-test):
   Every SQL string literal containing a parameterized LIKE (such as LIKE ? or LIKE LOWER(?))
   must follow it with an ESCAPE clause so user-supplied % and _ characters cannot act as wildcards.
3. SQLite SUM coalesce (app/internal/**/*.go, non-test):
   Every SQL string literal containing SUM(...) must wrap it in COALESCE(...) or IFNULL(...),
   or scan the result into sql.NullInt64 / sql.NullFloat64 in the enclosing function.
"""

import re
import sys

from common import fail_if_empty, gate_files, repo_root, report

INTERNAL_PREFIX = "app/internal/"
SERVER_PREFIX = "app/internal/server/"

FUNC_DECL_RE = re.compile(r"\bfunc\b")
TYPE_LITERAL_PREFIX_RE = re.compile(r"\b(?:struct|interface)\s*$")
HTTP_REQ_PARAM_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s+\*http\.Request\b")
WITH_DEADLINE_RE = re.compile(r"\bhttpx\.WithReadDeadline\s*\(")
RAW_READ_CALL_RE = re.compile(r"\b(?:json\.NewDecoder|io\.ReadAll)\s*\(")
BODY_WRAP_START_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*:?=\s*(?:http\.MaxBytesReader|io\.LimitReader)\s*\(")

_SQL_FUNC_PARAM = r"[A-Za-z_][A-Za-z0-9_]*\s*\([^()]*\?[^()]*\)"
_SQL_CONCAT_PART = rf"(?:'[^']*'|\?|{_SQL_FUNC_PARAM})"
PARAM_LIKE_RE = re.compile(
    rf"\bLIKE\s+(?:"
    rf"(?:[A-Za-z_][A-Za-z0-9_]*\s*\(\s*)+[^()]*\?[^()]*(?:\s*\))+"
    rf"|(?:'[^']*'\s*\|\|\s*)*(?:\?|{_SQL_FUNC_PARAM})(?:\s*\|\|\s*{_SQL_CONCAT_PART})*"
    rf")",
    re.IGNORECASE,
)
ESCAPE_AFTER_RE = re.compile(r"\s+ESCAPE\b", re.IGNORECASE)
SQL_QUERY_CONTEXT_RE = re.compile(r"\b(?:SELECT|FROM|WHERE|GROUP\s+BY|HAVING)\b", re.IGNORECASE)
SQL_SUM_CALL_RE = re.compile(r"(?<![A-Za-z0-9_])SUM\s*\(", re.IGNORECASE)
SQL_COALESCE_PREFIX_RE = re.compile(r"(?<![A-Za-z0-9_])(?:COALESCE|IFNULL)\s*$", re.IGNORECASE)
SQL_NULL_SCAN_RE = re.compile(r"\bsql\.Null(?:Int64|Float64)\b")


def _read_quoted(source: str, start: int, quote: str) -> int:
    """Return index just after a single-line Go quoted string or rune literal."""
    i, n = start + 1, len(source)
    while i < n and source[i] != quote and source[i] != "\n":
        i += 2 if source[i] == "\\" else 1
    return min(i + 1, n)


def _blank_preserving_newlines(text: str) -> str:
    return "".join("\n" if ch == "\n" else " " for ch in text)


def _scan_go_source(source: str) -> tuple[str, list[tuple[int, int, str]]]:
    """Blank comments and string contents (preserving 1:1 offsets and lines) and return string literals with offsets."""
    code: list[str] = []
    strings: list[tuple[int, int, str]] = []
    i, n, line = 0, len(source), 1
    while i < n:
        ch, two = source[i], source[i : i + 2]
        if two == "//":
            end = source.find("\n", i)
            stop = n if end < 0 else end
            code.append(_blank_preserving_newlines(source[i:stop]))
            i = stop
        elif two == "/*":
            end = source.find("*/", i + 2)
            stop = n if end < 0 else end + 2
            seg = source[i:stop]
            code.append(_blank_preserving_newlines(seg))
            line += seg.count("\n")
            i = stop
        elif ch in ('"', "'"):
            end = _read_quoted(source, i, ch)
            lit = source[i:end]
            if ch == '"':
                val = lit[1:-1] if len(lit) >= 2 and lit.endswith('"') else lit[1:]
                strings.append((line, i, val))
            code.append(_blank_preserving_newlines(lit))
            line += lit.count("\n")
            i = end
        elif ch == "`":
            end = source.find("`", i + 1)
            stop = n if end < 0 else end + 1
            lit = source[i:stop]
            val = lit[1:-1] if len(lit) >= 2 and lit.endswith("`") else lit[1:]
            strings.append((line, i, val))
            code.append(_blank_preserving_newlines(lit))
            line += lit.count("\n")
            i = stop
        else:
            line += ch == "\n"
            code.append(ch)
            i += 1
    return "".join(code), strings


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _find_matching_delim(code: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(open_idx, len(code)):
        if code[i] == open_ch:
            depth += 1
        elif code[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return len(code) - 1


def _find_func_body_brace(code: str, sig_start: int) -> int:
    """Locate the opening `{` of a Go function body, skipping balanced parens/brackets and inline type literals."""
    i, n = sig_start, len(code)
    paren, bracket = 0, 0
    while i < n:
        ch = code[i]
        if ch == "(":
            paren += 1
        elif ch == ")":
            if paren == 0:
                return -1
            paren -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            if bracket == 0:
                return -1
            bracket -= 1
        elif paren == 0 and bracket == 0:
            if ch in ("\n", ";", ",", "}"):
                return -1
            if ch == "{":
                if TYPE_LITERAL_PREFIX_RE.search(code[sig_start:i]):
                    i = _find_matching_delim(code, i, "{", "}") + 1
                    continue
                return i
        i += 1
    return -1


def _collect_checked_funcs(code: str) -> list[tuple[int, int, int]]:
    """Return (sig_start, body_start, body_end) for top-level Go functions and nested HTTP handler closures."""
    spans: list[tuple[int, int, int]] = []
    pos, n, top_end = 0, len(code), -1
    while pos < n:
        m = FUNC_DECL_RE.search(code, pos)
        if not m:
            break
        brace = _find_func_body_brace(code, m.end())
        if brace < 0:
            pos = m.end()
            continue
        end = _find_matching_delim(code, brace, "{", "}")
        if m.start() > top_end:
            spans.append((m.end(), brace, end))
            top_end = end
        elif HTTP_REQ_PARAM_RE.search(code[m.end() : brace]):
            spans.append((m.end(), brace, end))
        pos = brace + 1
    return spans


def _blank_inner_spans(body: str, base: int, inner: list[tuple[int, int]]) -> str:
    """Replace nested handler closure bodies with spaces (preserving newlines and offsets)."""
    if not inner:
        return body
    chars = list(body)
    for lo, hi in inner:
        for idx in range(lo - base, hi - base + 1):
            if chars[idx] != "\n":
                chars[idx] = " "
    return "".join(chars)


def _find_raw_body_reads(fn_body: str, req_names: set[str]) -> list[tuple[int, str]]:
    """Return (offset, req_name) inside fn_body where <req>.Body is read via NewDecoder or ReadAll."""
    req_pat = "|".join(re.escape(v) for v in sorted(req_names))
    req_body_re = re.compile(rf"\b({req_pat})\.Body\b")
    hits: dict[int, str] = {}
    read_calls: list[tuple[int, str]] = []
    for m in RAW_READ_CALL_RE.finditer(fn_body):
        close_idx = _find_matching_delim(fn_body, m.end() - 1, "(", ")")
        args = fn_body[m.end() : close_idx]
        read_calls.append((m.start(), args))
        body_m = req_body_re.search(args)
        if body_m:
            hits[m.start()] = body_m.group(1)
    for wrap in BODY_WRAP_START_RE.finditer(fn_body):
        var_name = wrap.group(1)
        if var_name in req_names:
            continue
        close_idx = _find_matching_delim(fn_body, wrap.end() - 1, "(", ")")
        body_m = req_body_re.search(fn_body[wrap.end() : close_idx])
        if not body_m:
            continue
        var_re = re.compile(rf"(?<!\.)\b{re.escape(var_name)}\b")
        for call_pos, args in read_calls:
            if call_pos > close_idx and var_re.search(args):
                hits.setdefault(call_pos, body_m.group(1))
    return sorted(hits.items())


def _check_body_deadlines(rel: str, code: str) -> list[str]:
    problems: list[str] = []
    spans = _collect_checked_funcs(code)
    for sig_start, start, end in spans:
        inner = [(st2, en2) for _, st2, en2 in spans if start < st2 and en2 < end]
        body = _blank_inner_spans(code[start : end + 1], start, inner)
        if WITH_DEADLINE_RE.search(body):
            continue
        req_names = set(HTTP_REQ_PARAM_RE.findall(code[sig_start:start])) or {"r"}
        for rel_off, req_name in _find_raw_body_reads(body, req_names):
            line = _line_of(code, start + rel_off)
            problems.append(
                f"{rel}:{line}: raw {req_name}.Body read without httpx.WithReadDeadline "
                "(use httpx.ReadJSON / httpx.ReadOptionalJSON / readJSON or call httpx.WithReadDeadline)"
            )
    return problems


def _check_sql_like_escape(rel: str, strings: list[tuple[int, int, str]]) -> list[str]:
    problems: list[str] = []
    for base_line, _, val in strings:
        if "like" not in val.lower() or "?" not in val:
            continue
        for m in PARAM_LIKE_RE.finditer(val):
            if ESCAPE_AFTER_RE.match(val, m.end()):
                continue
            line = base_line + val.count("\n", 0, m.start())
            problems.append(
                f"{rel}:{line}: parameterized SQL LIKE without ESCAPE clause (escape wildcards and add ESCAPE '\\')"
            )
    return problems


def _is_sum_coalesced(sql: str, sum_pos: int) -> bool:
    """Return True when `SUM(` at `sum_pos` is enclosed by an outer `COALESCE(` or `IFNULL(` call."""
    idx, depth = sum_pos - 1, 0
    while idx >= 0:
        ch = sql[idx]
        if ch == "'":
            idx -= 1
            while idx >= 0:
                if sql[idx] == "'":
                    if idx > 0 and sql[idx - 1] == "'":
                        idx -= 2
                        continue
                    break
                idx -= 1
        elif ch == ")":
            depth += 1
        elif ch == "(":
            if depth > 0:
                depth -= 1
            elif SQL_COALESCE_PREFIX_RE.search(sql[:idx]):
                return True
        idx -= 1
    return False


def _enclosing_func_has_null_scan(code: str, spans: list[tuple[int, int, int]], offset: int) -> bool:
    """Return True when an enclosing Go function body scans into sql.NullInt64 or sql.NullFloat64."""
    return any(start <= offset <= end and SQL_NULL_SCAN_RE.search(code[start : end + 1]) for _, start, end in spans)


def _check_sql_sum_coalesce(rel: str, code: str, strings: list[tuple[int, int, str]]) -> list[str]:
    problems: list[str] = []
    spans: list[tuple[int, int, int]] | None = None
    for base_line, offset, val in strings:
        if "sum" not in val.lower() or not SQL_QUERY_CONTEXT_RE.search(val):
            continue
        for m in SQL_SUM_CALL_RE.finditer(val):
            if _is_sum_coalesced(val, m.start()):
                continue
            if spans is None:
                spans = _collect_checked_funcs(code)
            if _enclosing_func_has_null_scan(code, spans, offset):
                continue
            line = base_line + val.count("\n", 0, m.start())
            problems.append(
                f"{rel}:{line}: uncoalesced SQLite SUM(...) "
                "(wrap in COALESCE(SUM(...), 0) or IFNULL(...), or scan into sql.NullInt64/sql.NullFloat64)"
            )
    return problems


def check_file(rel: str, source: str) -> list[str]:
    """Return all Go server body-deadline, SQL LIKE-escape, and SQLite SUM-coalesce violations for one file."""
    if not rel.startswith(INTERNAL_PREFIX) or rel.endswith("_test.go"):
        return []
    code, strings = _scan_go_source(source)
    problems: list[str] = []
    if rel.startswith(SERVER_PREFIX) and "/" not in rel[len(SERVER_PREFIX) :]:
        problems.extend(_check_body_deadlines(rel, code))
    problems.extend(_check_sql_like_escape(rel, strings))
    problems.extend(_check_sql_sum_coalesce(rel, code, strings))
    return problems


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = repo_root()
    files, explicit = gate_files(args, (".go",))
    files = [f for f in files if f.startswith(INTERNAL_PREFIX) and not f.endswith("_test.go")]
    if not explicit:
        fail_if_empty(files, "go-safety")
    problems: list[str] = []
    for rel in files:
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        problems.extend(check_file(rel, text))
    return report(
        "go-safety",
        problems,
        len(files),
        "Guard r.Body reads with httpx.WithReadDeadline/readJSON, add ESCAPE '\\' to SQL LIKE, "
        "and wrap SQLite SUM(...) in COALESCE/IFNULL or sql.Null*.",
    )


if __name__ == "__main__":
    sys.exit(main())
