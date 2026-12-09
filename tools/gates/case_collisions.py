# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Case-collision gate: no two tracked paths may differ only by ASCII letter case.

Usage: case_collisions.py   (reads git ls-files; no arguments)

macOS (APFS) and Windows (NTFS) default to case-insensitive filesystems. Two tracked files or directories whose names
differ only by ASCII case (for example LICENSES/ and licenses/) corrupt checkouts on those platforms.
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


def tracked_paths(root: str) -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], capture_output=True, text=True, check=True, cwd=root)
    return [p for p in out.stdout.split("\0") if p]


def main() -> int:
    root = repo_root()
    paths = tracked_paths(str(root))
    problems = find_collisions(paths)
    return report(
        "case-collisions",
        problems,
        len(paths),
        "Rename one of the colliding paths so macOS APFS and Windows NTFS checkouts stay clean.",
    )


if __name__ == "__main__":
    sys.exit(main())
