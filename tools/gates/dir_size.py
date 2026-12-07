# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Directory-size gate: no source directory of the engine or the installer holds more than 60 files.

Usage: dir_size.py [FILE...]  (no arguments: every directory; with files: the directories they lie in)

60: a directory an agent lists and reads in one pass, like the 500-line file limit (decision D6 of the target layout,
docs/contribute/development.md "Layout of the repository"). A flat directory that grows past it is split by role
(a subdirectory per part), never by number. Files directly in the directory count, subdirectories do not.
"""

import posixpath
import sys

from common import EXCLUDED_PREFIXES, repo_root, report, tracked_files

LIMIT = 60
ROOTS = ("engine/", "installer/")


def counts(files: list[str]) -> dict[str, int]:
    found: dict[str, int] = {}
    for f in files:
        d = posixpath.dirname(f)
        found[d] = found.get(d, 0) + 1
    return found


def main() -> int:
    root = repo_root().resolve()
    files = [f for f in tracked_files(("",)) if f.startswith(ROOTS)]
    per_dir = counts(files)
    if sys.argv[1:]:
        wanted = set()
        for arg in sys.argv[1:]:
            rel = posixpath.relpath(posixpath.abspath(arg), root.as_posix())
            wanted.add(posixpath.dirname(rel))
        per_dir = {d: n for d, n in per_dir.items() if d in wanted}
    per_dir = {d: n for d, n in per_dir.items() if not (d + "/").startswith(EXCLUDED_PREFIXES)}
    problems = [f"{d}/: {n} files > {LIMIT}" for d, n in sorted(per_dir.items()) if n > LIMIT]
    return report("dir-size", problems, len(per_dir), "Split the directory by role into subdirectories.")


if __name__ == "__main__":
    sys.exit(main())
