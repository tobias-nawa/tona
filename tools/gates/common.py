# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Shared helpers for the code gates: which files count as source, and how a gate fails."""

import os
import subprocess
import sys
from pathlib import Path

# Vendored code is not ours to reshape; everything else is.
EXCLUDED_PREFIXES = ("engine/third_party/",)

CPP_SUFFIXES = (".cpp", ".h", ".hpp", ".hip", ".cu")
# Size gates also cover the Metal backend; clang-tidy does not (its compile database is Linux only)
SIZE_SUFFIXES = (*CPP_SUFFIXES, ".mm", ".metal")
SCRIPT_SUFFIXES = (".py", ".sh")
# tona-app (app/): Go and the browser code it embeds; the size gates hold for them as for C++
APP_SUFFIXES = (".go", ".js")


def repo_root() -> Path:
    out = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True)
    return Path(out.stdout.strip())


def tracked_files(suffixes: tuple[str, ...]) -> list[str]:
    """Tracked and staged-new files with one of the suffixes, relative to the repo root."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=True,
        cwd=repo_root(),
    )
    files = [f for f in out.stdout.split("\0") if f and f.endswith(suffixes)]
    return sorted(f for f in files if not f.startswith(EXCLUDED_PREFIXES))


def gate_files(argv: list[str], suffixes: tuple[str, ...]) -> tuple[list[str], bool]:
    """Files to check and whether they were given explicitly.

    Without arguments: every tracked source file. With arguments (pre-commit passes the changed files): only those,
    reduced to the suffixes and exclusions of the gate, as paths relative to the repo root.
    """
    if not argv:
        return tracked_files(suffixes), False
    root = repo_root().resolve()
    files = []
    for arg in argv:
        path = Path(arg).resolve()
        rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else arg
        if rel.endswith(suffixes) and not rel.startswith(EXCLUDED_PREFIXES) and path.is_file():
            files.append(rel)
    return sorted(set(files)), True


def fail_if_empty(files: list[str], gate: str) -> None:
    # A gate that found nothing to check must not report success.
    if not files:
        print(f"{gate}: no files found to check", file=sys.stderr)
        sys.exit(2)


def report(gate: str, problems: list[str], checked: int, hint: str) -> int:
    if not problems:
        print(f"{gate}: ok ({checked} checked)")
        return 0
    for p in problems:
        print(p, file=sys.stderr)
    print(f"{gate}: {len(problems)} violation(s). {hint}", file=sys.stderr)
    return 1


# Pull requests of these accounts carry no template, a capitalised title and a bot sign-off; their commits are
# squashed away and their text is generated, so the gates that read the text or the commits skip them.
BOT_AUTHORS = ("dependabot[bot]",)


def is_bot_pull_request() -> bool:
    return os.environ.get("PR_AUTHOR", "") in BOT_AUTHORS


_RAW_DELIM_FORBIDDEN = frozenset(" ()\\\t\v\f\n\r")
_LITERAL_PREFIXES = ("u8", "u", "U", "L")


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _is_literal_prefix(text: str, pos: int) -> bool:
    if pos == 0 or not _is_ident_char(text[pos - 1]):
        return True
    for prefix in _LITERAL_PREFIXES:
        start = pos - len(prefix)
        if start >= 0 and text[start:pos] == prefix and (start == 0 or not _is_ident_char(text[start - 1])):
            return True
    return False


def _scan_raw_string(text: str, pos: int) -> int:
    """Return end index after a C++ raw string starting at R\", or -1 if not a raw string."""
    open_paren = text.find("(", pos + 2)
    if open_paren == -1 or open_paren - (pos + 2) > 16:
        return -1
    delim = text[pos + 2 : open_paren]
    if any(ch in _RAW_DELIM_FORBIDDEN for ch in delim):
        return -1
    end_marker = f'){delim}"'
    end = text.find(end_marker, open_paren + 1)
    return len(text) if end == -1 else end + len(end_marker)


def _scan_quoted(text: str, pos: int, quote: str) -> int:
    """Return end index after a C++ string or char literal starting at pos."""
    i = pos + 1
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 3 if text.startswith("\\\r\n", i) else 2
            continue
        if ch == quote:
            return i + 1
        if ch == "\n":
            return i
        i += 1
    return n


def _scan_line_comment(text: str, pos: int) -> tuple[int, str]:
    """Scan // ... including backslash line continuations; return (end, preserved newlines)."""
    i = pos + 2
    n = len(text)
    newlines = 0
    while i < n:
        nl = text.find("\n", i)
        if nl == -1:
            return n, "\n" * newlines
        line_end = nl - 1 if nl > i and text[nl - 1] == "\r" else nl
        if line_end > i and text[line_end - 1] == "\\":
            newlines += 1
            i = nl + 1
            continue
        return nl, "\n" * newlines
    return n, "\n" * newlines


def _scan_block_comment(text: str, pos: int) -> tuple[int, str]:
    """Scan /* ... */; replace with preserved newlines or a single space."""
    end = text.find("*/", pos + 2)
    stop = len(text) if end == -1 else end + 2
    newlines = text.count("\n", pos, stop)
    return stop, "\n" * newlines if newlines else " "


def _scan_literal(text: str, pos: int) -> int:
    """Return end index after a C++ string, raw string, or char literal at pos, or -1."""
    ch = text[pos]
    if ch == "R" and text.startswith('R"', pos) and _is_literal_prefix(text, pos):
        return _scan_raw_string(text, pos)
    if ch == '"':
        return _scan_quoted(text, pos, '"')
    if ch == "'" and _is_literal_prefix(text, pos):
        return _scan_quoted(text, pos, "'")
    return -1


def strip_cpp_comments(text: str) -> str:
    """Strip C++ // and /* */ comments while preserving string/char literals and line numbers."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        pair = text[i : i + 2]
        if pair == "//":
            i, repl = _scan_line_comment(text, i)
            out.append(repl)
        elif pair == "/*":
            i, repl = _scan_block_comment(text, i)
            out.append(repl)
        elif (end := _scan_literal(text, i)) != -1:
            out.append(text[i:end])
            i = end
        else:
            out.append(text[i])
            i += 1
    return "".join(out)
