# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Merge conflict marker gate: reject unresolved git conflict markers in text files.

Usage: conflict_markers.py [FILE...]  (no arguments: all tracked text files)

Checks each line for unresolved conflict markers:
- Lines starting with 7 '<' characters followed by a space (start of conflict block).
- Exact 7 '=' separator lines only while inside an active conflict block, so Markdown setext
  headings ('=======') outside a conflict block never produce false positives.
- Lines starting with 7 '>' characters followed by a space (end of conflict block).
"""

import subprocess
import sys
from pathlib import Path

from common import EXCLUDED_PREFIXES, fail_if_empty, repo_root, report

START_MARKER = "<" * 7 + " "
SEP_MARKER = "=" * 7
END_MARKER = ">" * 7 + " "
BINARY_PROBE_BYTES = 8192


def _is_binary(path: Path) -> bool:
    """Return True when the file looks binary (contains a NUL byte in the initial chunk)."""
    try:
        with path.open("rb") as fh:
            return b"\x00" in fh.read(BINARY_PROBE_BYTES)
    except OSError:
        return True


def _tracked_all(root: Path) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=True,
        cwd=root,
    )
    return sorted(f for f in out.stdout.split("\0") if f and not f.startswith(EXCLUDED_PREFIXES))


def _target_files(root: Path, argv: list[str]) -> tuple[list[str], bool]:
    if not argv:
        return _tracked_all(root), False
    resolved_root = root.resolve()
    files: list[str] = []
    for arg in argv:
        path = Path(arg).resolve()
        rel = path.relative_to(resolved_root).as_posix() if path.is_relative_to(resolved_root) else arg
        if not rel.startswith(EXCLUDED_PREFIXES) and path.is_file():
            files.append(rel)
    return sorted(set(files)), True


def check_text(rel: str, text: str) -> list[str]:
    """Return merge conflict marker violations for one decoded text file."""
    problems: list[str] = []
    in_conflict = False
    for line_no, raw_line in enumerate(text.splitlines(), 1):
        if raw_line.startswith(START_MARKER):
            in_conflict = True
            problems.append(f"{rel}:{line_no}: merge conflict marker")
        elif raw_line == SEP_MARKER and in_conflict:
            problems.append(f"{rel}:{line_no}: merge conflict marker")
        elif raw_line.startswith(END_MARKER):
            problems.append(f"{rel}:{line_no}: merge conflict marker")
            in_conflict = False
    return problems


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = repo_root()
    files, explicit = _target_files(root, args)
    if not explicit:
        fail_if_empty(files, "conflict-markers")
    problems: list[str] = []
    checked = 0
    for rel in files:
        path = root / rel
        if not path.is_file() or _is_binary(path):
            continue
        checked += 1
        text = path.read_text(encoding="utf-8", errors="replace")
        problems.extend(check_text(rel, text))
    return report(
        "conflict-markers",
        problems,
        checked,
        "Resolve all git merge conflict markers before committing.",
    )


if __name__ == "__main__":
    sys.exit(main())
