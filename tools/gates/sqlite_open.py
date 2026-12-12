# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""SQLite open and URI gate: keep SQLite connection setup inside app/internal/migrate/.

Usage: sqlite_open.py [FILE...]  (no arguments: all tracked Go files under app/)

All SQLite stores in tona-app open databases through migrate.OpenSQLite so directory/file permissions (0700/0600),
Windows-safe file: URI encoding, WAL/PRAGMA setup, and migrations stay in one place.

Rules for app/**/*.go outside app/internal/migrate/:
1. No raw sql.Open("sqlite", ...) or sql.Open("sqlite3", ...) in production code (app/internal/backup/sqlite.go is the
   single low-level exception for read-only integrity checks, VACUUM INTO snapshots, and post-restore epoch rotation; it
   still delegates URI encoding to migrate.SQLiteDSN).
2. No hand-built SQLite file: DSN strings (such as fmt.Sprintf("file:%s..."), "file:" + path, "file::memory:...", or
   url.URL{Scheme: "file", ...}) anywhere outside app/internal/migrate/, including tests.
"""

import re
import sys

from common import fail_if_empty, gate_files, repo_root, report

MIGRATE_PREFIX = "app/internal/migrate/"
# Low-level backup utilities open existing files read-only (mode=ro&immutable=1) or for VACUUM INTO without O_CREATE.
ALLOWED_SQL_OPEN = {"app/internal/backup/sqlite.go"}

SQL_OPEN_RE = re.compile(r'\bsql\.Open\s*\(\s*(?:"sqlite3?"|`sqlite3?`)')
URL_FILE_SCHEME_RE = re.compile(r'\bScheme\s*(?::|=(?!=))\s*(?:"file"|`file`)')
SQLITE_DSN_HINT_RE = re.compile(
    r":memory:|%[sqv]|\.(?:db|sqlite3?)(?:\b|\?|$)|[?&](?:_pragma|_txlock|mode|cache|immutable|_busy_timeout|_journal_mode|_foreign_keys)=",
    re.IGNORECASE,
)
WS_RE = re.compile(r"\s*")


def _read_quoted(source: str, start: int, quote: str) -> int:
    """Return index just after a single-line Go quoted string or rune literal."""
    i, n = start + 1, len(source)
    while i < n and source[i] != quote and source[i] != "\n":
        i += 2 if source[i] == "\\" else 1
    return min(i + 1, n)


def _scan_go_tokens(source: str) -> tuple[str, list[tuple[int, str, int]]]:
    """Strip Go comments while preserving newlines and collect string literals as (line, value, code_end_index)."""
    out: list[str] = []
    strings: list[tuple[int, str, int]] = []
    i, n, line, out_len = 0, len(source), 1, 0
    while i < n:
        ch, two = source[i], source[i : i + 2]
        if two == "//":
            end = source.find("\n", i)
            i = n if end < 0 else end
        elif two == "/*":
            end = source.find("*/", i + 2)
            stop = n if end < 0 else end + 2
            nl = source.count("\n", i, stop)
            rep = "\n" * nl + " "
            out.append(rep)
            out_len += len(rep)
            line += nl
            i = stop
        elif ch == '"':
            end = _read_quoted(source, i, '"')
            lit = source[i:end]
            out.append(lit)
            out_len += len(lit)
            strings.append((line, lit[1:-1] if len(lit) >= 2 and lit.endswith('"') else lit[1:], out_len))
            i = end
        elif ch == "`":
            end = source.find("`", i + 1)
            stop = n if end < 0 else end + 1
            lit = source[i:stop]
            out.append(lit)
            out_len += len(lit)
            strings.append((line, lit[1:-1] if len(lit) >= 2 and lit.endswith("`") else lit[1:], out_len))
            line += lit.count("\n")
            i = stop
        elif ch == "'":
            end = _read_quoted(source, i, "'")
            lit = source[i:end]
            out.append(lit)
            out_len += len(lit)
            i = end
        else:
            line += ch == "\n"
            out.append(ch)
            out_len += 1
            i += 1
    return "".join(out), strings


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _is_raw_sqlite_file_dsn(value: str, after: str) -> bool:
    """Return True when a Go string literal constructs a raw SQLite file: URI."""
    lower = value.lower()
    if not lower.startswith("file:"):
        return False
    rest = lower[5:]
    if rest.startswith((" ", "\t")):
        return False
    if rest in ("", "//", "///") and re.match(r"\s*\+", after):
        return True
    if rest and re.match(r"\s*\+", after) and not rest.startswith("///"):
        return True
    return bool(SQLITE_DSN_HINT_RE.search(rest))


def check_file(rel: str, source: str) -> list[str]:
    """Return all SQLite open / raw DSN violations for one Go source file."""
    if not rel.startswith("app/") or rel.startswith(MIGRATE_PREFIX):
        return []
    code, strings = _scan_go_tokens(source)
    problems: list[str] = []
    is_test = rel.endswith("_test.go")
    if not is_test and rel not in ALLOWED_SQL_OPEN:
        for m in SQL_OPEN_RE.finditer(code):
            line = _line_of(code, m.start())
            problems.append(
                f"{rel}:{line}: raw sql.Open for SQLite outside app/internal/migrate/ (use migrate.OpenSQLite)"
            )
    for line, val, end_idx in strings:
        ws_end = WS_RE.match(code, end_idx).end()
        if _is_raw_sqlite_file_dsn(val, code[ws_end : ws_end + 16]):
            problems.append(
                f"{rel}:{line}: raw file: SQLite DSN construction (use migrate.SQLiteDSN or migrate.OpenSQLite)"
            )
    for m in URL_FILE_SCHEME_RE.finditer(code):
        line = _line_of(code, m.start())
        problems.append(
            f'{rel}:{line}: raw url.URL Scheme:"file" outside app/internal/migrate/ (use migrate.SQLiteDSN)'
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = repo_root()
    files, explicit = gate_files(args, (".go",))
    files = [f for f in files if f.startswith("app/")]
    if not explicit:
        fail_if_empty(files, "sqlite-open")
    problems: list[str] = []
    for rel in files:
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        problems += check_file(rel, text)
    return report(
        "sqlite-open",
        problems,
        len(files),
        "Open SQLite databases with migrate.OpenSQLite and build URIs with migrate.SQLiteDSN.",
    )


if __name__ == "__main__":
    sys.exit(main())
