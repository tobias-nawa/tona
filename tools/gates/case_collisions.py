# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Portable-path gate: no two tracked paths may differ only by ASCII letter case, and no tracked path is a symlink.

Usage: case_collisions.py   (reads git ls-files; no arguments)

macOS (APFS) and Windows (NTFS) default to case-insensitive filesystems. Two tracked files or directories whose names
differ only by ASCII case (for example LICENSES/ and licenses/) corrupt checkouts on those platforms. Windows checkouts
and `git archive | tar -x` on Windows runners cannot create symlinks without developer mode, so the source archive fails
to unpack; a tracked symlink must be a copy of its target instead.
"""

import string
import subprocess
import sys

from common import repo_root, report

ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


def ascii_lower(path: str) -> str:
    return path.translate(ASCII_LOWER)


def find_collisions(paths: list[str]) -> list[str]:
    """Return human-readable reports for every pair/group of paths or directory prefixes colliding in ASCII case."""
    seen: dict[tuple[str, str], set[str]] = {}
    for raw in paths:
        parts = [p for p in raw.split("/") if p]
        for depth in range(1, len(parts) + 1):
            prefix = "/".join(parts[:depth])
            parent_key = ascii_lower("/".join(parts[: depth - 1]))
            child_key = ascii_lower(parts[depth - 1])
            seen.setdefault((parent_key, child_key), set()).add(prefix)
    problems = []
    for variants in seen.values():
        if len(variants) > 1:
            joined = " vs ".join(sorted(variants))
            problems.append(f"case collision: {joined}")
    return sorted(problems)


def find_symlinks(stage_lines: list[str]) -> list[str]:
    """Reports for every `git ls-files -s` line whose mode is 120000 (a symlink)."""
    return [
        f"symlink: {line.split(chr(9), 1)[1]} (copy the target instead)"
        for line in stage_lines
        if line.startswith("120000 ")
    ]


def staged_entries(root: str) -> list[str]:
    out = subprocess.run(["git", "ls-files", "-s", "-z"], capture_output=True, text=True, check=True, cwd=root)
    return [p for p in out.stdout.split("\0") if p]


def tracked_paths(root: str) -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], capture_output=True, text=True, check=True, cwd=root)
    return [p for p in out.stdout.split("\0") if p]


def main() -> int:
    root = repo_root()
    paths = tracked_paths(str(root))
    problems = find_collisions(paths) + find_symlinks(staged_entries(str(root)))
    return report(
        "case-collisions",
        problems,
        len(paths),
        "Rename colliding paths and replace each symlink by a copy, so macOS and Windows checkouts stay clean.",
    )


if __name__ == "__main__":
    sys.exit(main())
