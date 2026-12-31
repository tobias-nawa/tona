# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""SPDX gate: every first-party source file carries Copyright and SPDX-License-Identifier headers.

Usage: spdx.py [FILE...]  (no arguments: every tracked first-party source file)

Checks the top 10 lines of each tracked first-party source file (excluding vendored third-party code) for:
- a Copyright notice in the file's native comment syntax;
- `SPDX-License-Identifier: MIT` in the file's native comment syntax;
- any shebang (`#!`) kept on line 1.
"""

import re
import sys
from pathlib import Path

from common import EXCLUDED_PREFIXES, fail_if_empty, repo_root, report, tracked_files

HEADER_WINDOW = 10
SPDX_TAG = "SPDX-License-Identifier: MIT"

C_SUFFIXES = (".c", ".cc", ".cpp", ".h", ".hpp", ".hip", ".cu", ".mm", ".m", ".metal", ".go", ".js", ".swift", ".kt")
HASH_SUFFIXES = (".py", ".sh", ".ps1", ".cmake")
CSS_SUFFIXES = (".css",)
EXACT_NAMES = ("CMakeLists.txt",)
ALL_SUFFIXES = (*C_SUFFIXES, *HASH_SUFFIXES, *CSS_SUFFIXES)
EXTRA_EXCLUDED = (*EXCLUDED_PREFIXES, "app/web/fonts/", "data/mini-models/")

C_COMMENT = re.compile(r"^\s*(?://|/\*|\*)\s*(.+?)\s*(?:\*/)?\s*$")
HASH_COMMENT = re.compile(r"^\s*#\s*(.+?)\s*$")
CSS_COMMENT = re.compile(r"^\s*(?:/\*|\*)\s*(.+?)\s*(?:\*/)?\s*$")
COPYRIGHT_RE = re.compile(r"\bCopyright\b")


def comment_kind(rel: str) -> str | None:
    """Return comment family ('c', 'hash', 'css') for an eligible source file, or None if exempt."""
    if rel.startswith(EXTRA_EXCLUDED):
        return None
    name = Path(rel).name
    if name in EXACT_NAMES or rel.endswith(HASH_SUFFIXES):
        return "hash"
    if rel.endswith(C_SUFFIXES):
        return "c"
    if rel.endswith(CSS_SUFFIXES):
        return "css"
    return None


def header_lines(kind: str) -> tuple[str, str]:
    """Return the canonical 2-line Copyright + SPDX header for a comment family."""
    if kind == "c":
        return ("// Copyright the Tona contributors.", f"// {SPDX_TAG}")
    if kind == "hash":
        return ("# Copyright the Tona contributors.", f"# {SPDX_TAG}")
    if kind == "css":
        return ("/* Copyright the Tona contributors. */", f"/* {SPDX_TAG} */")
    raise ValueError(f"unsupported comment kind: {kind!r}")


def extract_comment(line: str, kind: str) -> str | None:
    """Return the stripped comment text of a single header line, or None if not a comment."""
    pattern = {"c": C_COMMENT, "hash": HASH_COMMENT, "css": CSS_COMMENT}[kind]
    m = pattern.match(line)
    return m.group(1) if m else None


def check_text(rel: str, text: str) -> list[str]:
    """Check one file's text and return any SPDX/Copyright header violations."""
    kind = comment_kind(rel)
    if kind is None:
        return []
    lines = text.lstrip("\ufeff").splitlines()[:HEADER_WINDOW]
    problems: list[str] = []
    for idx, line in enumerate(lines[1:], start=2):
        if line.startswith("#!"):
            problems.append(f"{rel}:{idx}: shebang must stay on line 1")
    has_spdx = False
    has_copy = False
    for idx, line in enumerate(lines):
        if idx == 0 and line.startswith("#!"):
            continue
        body = extract_comment(line, kind)
        if body is None:
            continue
        if body == SPDX_TAG:
            has_spdx = True
        if COPYRIGHT_RE.search(body):
            has_copy = True
    if not has_copy:
        problems.append(f"{rel}:1: missing Copyright header in top {HEADER_WINDOW} lines")
    if not has_spdx:
        problems.append(f"{rel}:1: missing `{SPDX_TAG}` header in top {HEADER_WINDOW} lines")
    return problems


def select_files(argv: list[str], root: Path) -> tuple[list[str], bool]:
    """Resolve target files relative to repo root, filtering to eligible first-party sources."""
    if not argv:
        candidates = tracked_files((*ALL_SUFFIXES, *EXACT_NAMES))
        return sorted(f for f in candidates if comment_kind(f) is not None), False
    resolved_root = root.resolve()
    out: list[str] = []
    for arg in argv:
        path = Path(arg).resolve()
        rel = path.relative_to(resolved_root).as_posix() if path.is_relative_to(resolved_root) else arg
        if comment_kind(rel) is not None and path.is_file():
            out.append(rel)
    return sorted(set(out)), True


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = repo_root()
    files, explicit = select_files(args, root)
    if not explicit:
        fail_if_empty(files, "spdx")
    problems: list[str] = []
    for rel in files:
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        problems += check_text(rel, text)
    hint = "Add Copyright and SPDX-License-Identifier: MIT headers in the top 10 lines."
    return report("spdx", problems, len(files), hint)


if __name__ == "__main__":
    sys.exit(main())
