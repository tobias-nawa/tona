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
TYPE_LITERAL_PREFIX_RE = re.compile(r"\b(?:struct|interface)\s*$")
HTTP_REQ_PARAM_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s+\*http\.Request\b")
WITH_DEADLINE_RE = re.compile(r"\bhttpx\.WithReadDeadline\s*\(")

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


def _find_func_body_brace(code: str, sig_start: int) -> int:
    """Locate the opening `{` of a Go function body, skipping balanced parens/brackets and inline type literals."""
    i, n = sig_start, len(code)
    paren, bracket = 0, 0
    while i < n:
        ch = code[i]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif paren == 0 and bracket == 0:
            if ch in ("\n", ";"):
                return -1
            if ch == "{":
                if TYPE_LITERAL_PREFIX_RE.search(code[sig_start:i]):
                    i = _find_matching_brace(code, i) + 1
                    continue
                return i
        i += 1
    return -1


def _iter_top_level_funcs(code: str) -> list[tuple[int, int, int]]:
    """Return (sig_start, body_start, body_end) spans for top-level Go functions and package-level func literals."""
    spans: list[tuple[int, int, int]] = []
    pos, n = 0, len(code)
    while pos < n:
        m = FUNC_DECL_RE.search(code, pos)
        if not m:
            break
        brace = _find_func_body_brace(code, m.end())
        if brace < 0:
            pos = m.end()
            continue
        end = _find_matching_brace(code, brace)
        spans.append((m.end(), brace, end))
        pos = end + 1
    return spans


def _find_raw_body_reads(fn_body: str, req_names: set[str]) -> list[tuple[int, str]]:
    """Return (offset, req_name) inside fn_body where <req>.Body is read via NewDecoder or ReadAll."""
    req_pat = "|".join(re.escape(v) for v in sorted(req_names))
    raw_decode_re = re.compile(rf"\b(?:json\.NewDecoder|io\.ReadAll)\s*\([^;\n]*\b({req_pat})\.Body\b")
    body_wrap_re = re.compile(
        rf"\b([A-Za-z_][A-Za-z0-9_]*)\s*:?=\s*(?:http\.MaxBytesReader|io\.LimitReader)\s*\([^;\n]*\b({req_pat})\.Body\b"
    )
    hits: dict[int, str] = {m.start(): m.group(1) for m in raw_decode_re.finditer(fn_body)}
    for wrap in body_wrap_re.finditer(fn_body):
        var_name, req_name = wrap.group(1), wrap.group(2)
        if var_name in req_names:
            continue
        var_read_re = re.compile(rf"\b(?:json\.NewDecoder|io\.ReadAll)\s*\(\s*{re.escape(var_name)}\b")
        for read_m in var_read_re.finditer(fn_body, wrap.end()):
            hits.setdefault(read_m.start(), req_name)
    return sorted(hits.items())


def _check_body_deadlines(rel: str, code: str) -> list[str]:
    problems: list[str] = []
    for sig_start, start, end in _iter_top_level_funcs(code):
        sig_and_body = code[sig_start : end + 1]
        body = code[start : end + 1]
        if WITH_DEADLINE_RE.search(body):
            continue
        req_names = set(HTTP_REQ_PARAM_RE.findall(sig_and_body)) or {"r"}
        for rel_off, req_name in _find_raw_body_reads(body, req_names):
            line = _line_of(code, start + rel_off)
            problems.append(
                f"{rel}:{line}: raw {req_name}.Body read without httpx.WithReadDeadline "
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
