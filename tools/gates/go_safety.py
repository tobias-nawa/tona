# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Go safety gate: enforce HTTP body read deadlines and escaped SQL LIKE queries.

Usage: go_safety.py [FILE...]  (no arguments: all tracked non-test Go files under app/internal/)

Rules:
1. HTTP body read deadline (app/internal/server/*.go, non-test):
   Raw json.NewDecoder(...) or io.ReadAll(...) reading r.Body (directly or via LimitReader /
   MaxBytesReader) must be guarded by httpx.WithReadDeadline in the enclosing function, or use
   httpx.ReadJSON / httpx.ReadOptionalJSON / readJSON instead.
2. SQL LIKE escape (app/internal/**/*.go, non-test):
   Every SQL string literal containing a parameterized LIKE (such as LIKE ? or LIKE LOWER(?))
   must follow it with an ESCAPE clause so user-supplied % and _ characters cannot act as wildcards.
"""

import re
import sys

from common import fail_if_empty, gate_files, repo_root, report

INTERNAL_PREFIX = "app/internal/"
SERVER_PREFIX = "app/internal/server/"

FUNC_DECL_RE = re.compile(r"\bfunc\b")
RAW_DECODE_BODY_RE = re.compile(
    r"\b(?:json\.NewDecoder|io\.ReadAll)\s*\([^;\n]*\br\.Body\b",
)
BODY_WRAP_VAR_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*:?=\s*(?:http\.MaxBytesReader|io\.LimitReader)\s*\([^;\n]*\br\.Body\b",
)
WITH_DEADLINE_RE = re.compile(r"\bhttpx\.WithReadDeadline\s*\(")

PARAM_LIKE_RE = re.compile(
    r"\bLIKE\s+(?:(?:LOWER|UPPER|TRIM)\s*\(\s*\?\s*\)|'[^']*'\s*\|\|\s*\?(?:\s*\|\|\s*'[^']*')?|\?)",
    re.IGNORECASE,
)
ESCAPE_AFTER_RE = re.compile(r"\s+ESCAPE\b", re.IGNORECASE)


def _read_quoted(source: str, start: int, quote: str) -> int:
    """Return index just after a single-line Go quoted string or rune literal."""
    i, n = start + 1, len(source)
    while i < n and source[i] != quote and source[i] != "\n":
        i += 2 if source[i] == "\\" else 1
    return min(i + 1, n)


def _blank_preserving_newlines(text: str) -> str:
    return "".join("\n" if ch == "\n" else " " for ch in text)


def _scan_go_source(source: str) -> tuple[str, list[tuple[int, str]]]:
    """Strip comments and string contents (preserving line numbers) and return all string literals."""
    code: list[str] = []
    strings: list[tuple[int, str]] = []
    i, n, line = 0, len(source), 1
    while i < n:
        ch, two = source[i], source[i : i + 2]
        if two == "//":
            end = source.find("\n", i)
            i = n if end < 0 else end
        elif two == "/*":
            end = source.find("*/", i + 2)
            stop = n if end < 0 else end + 2
            nl = source.count("\n", i, stop)
            code.append("\n" * nl + " ")
            line += nl
            i = stop
        elif ch in ('"', "'"):
            end = _read_quoted(source, i, ch)
            lit = source[i:end]
            if ch == '"':
                val = lit[1:-1] if len(lit) >= 2 and lit.endswith('"') else lit[1:]
                strings.append((line, val))
            code.append(_blank_preserving_newlines(lit))
            i = end
        elif ch == "`":
            end = source.find("`", i + 1)
            stop = n if end < 0 else end + 1
            lit = source[i:stop]
            val = lit[1:-1] if len(lit) >= 2 and lit.endswith("`") else lit[1:]
            strings.append((line, val))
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


def _find_matching_brace(code: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(code)):
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return len(code) - 1


def _iter_top_level_funcs(code: str) -> list[tuple[int, int]]:
    """Return (body_start, body_end) index spans for top-level Go function declarations."""
    spans: list[tuple[int, int]] = []
    pos, n = 0, len(code)
    while pos < n:
        m = FUNC_DECL_RE.search(code, pos)
        if not m:
            break
        # Only top-level declarations start at column 0 (ignoring leading spaces on the line).
        line_start = code.rfind("\n", 0, m.start()) + 1
        if code[line_start : m.start()].strip():
            pos = m.end()
            continue
        brace = code.find("{", m.end())
        newline = code.find("\n", m.end())
        if brace < 0 or (newline >= 0 and brace > newline and "(" not in code[m.end() : newline]):
            pos = m.end()
            continue
        end = _find_matching_brace(code, brace)
        spans.append((brace, end))
        pos = end + 1
    return spans


def _find_raw_body_reads(fn_body: str) -> list[int]:
    """Return character offsets inside fn_body where r.Body is read via NewDecoder or ReadAll."""
    hits = [m.start() for m in RAW_DECODE_BODY_RE.finditer(fn_body)]
    for wrap in BODY_WRAP_VAR_RE.finditer(fn_body):
        var_name = wrap.group(1)
        if var_name == "r":
            continue
        var_read_re = re.compile(rf"\b(?:json\.NewDecoder|io\.ReadAll)\s*\(\s*{re.escape(var_name)}\b")
        for read_m in var_read_re.finditer(fn_body, wrap.end()):
            hits.append(read_m.start())
    return sorted(set(hits))


def _check_body_deadlines(rel: str, code: str) -> list[str]:
    problems: list[str] = []
    for start, end in _iter_top_level_funcs(code):
        body = code[start : end + 1]
        if WITH_DEADLINE_RE.search(body):
            continue
        for rel_off in _find_raw_body_reads(body):
            line = _line_of(code, start + rel_off)
            problems.append(
                f"{rel}:{line}: raw r.Body read without httpx.WithReadDeadline "
                "(use httpx.ReadJSON / httpx.ReadOptionalJSON / readJSON or call httpx.WithReadDeadline)"
            )
    return problems


def _check_sql_like_escape(rel: str, strings: list[tuple[int, str]]) -> list[str]:
    problems: list[str] = []
    for base_line, val in strings:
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


def check_file(rel: str, source: str) -> list[str]:
    """Return all Go server body-deadline and SQL LIKE-escape violations for one Go file."""
    if not rel.startswith(INTERNAL_PREFIX) or rel.endswith("_test.go"):
        return []
    code, strings = _scan_go_source(source)
    problems: list[str] = []
    if rel.startswith(SERVER_PREFIX) and "/" not in rel[len(SERVER_PREFIX) :]:
        problems.extend(_check_body_deadlines(rel, code))
    problems.extend(_check_sql_like_escape(rel, strings))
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
        "Guard r.Body reads with httpx.WithReadDeadline/readJSON and add ESCAPE '\\' to parameterized SQL LIKE.",
    )


if __name__ == "__main__":
    sys.exit(main())
