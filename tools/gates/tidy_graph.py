# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The include graph that tidy.py plans with: which sources include a changed header, directly or through headers."""

import re
import subprocess
from pathlib import Path

from common import CPP_SUFFIXES, repo_root

TIDY_SUFFIXES = (*CPP_SUFFIXES, ".mm")
INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)
HEADER_SUFFIXES = (".h", ".hpp")


def is_header(name: str) -> bool:
    return name.endswith(HEADER_SUFFIXES)


def resolve_include(root: Path, includer: str, name: str, tree: str) -> str | None:
    for candidate in (Path(includer).parent / name, Path(tree) / name):
        if (root / candidate).is_file():
            return candidate.as_posix()
    return None


def tree_files(tree: str) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", tree],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=True,
        cwd=repo_root(),
    )
    return [p for p in out.stdout.split("\0") if p]


def reverse_includes(tree: str) -> dict[str, set[str]]:
    """Header -> files of the tree that include it directly (quoted includes only)."""
    root = repo_root()
    users: dict[str, set[str]] = {}
    for name in tree_files(tree):
        if not name.endswith(TIDY_SUFFIXES):
            continue
        path = root / name
        if not path.is_file():
            continue
        for inc in INCLUDE.findall(path.read_text(errors="replace")):
            target = resolve_include(root, name, inc, tree)
            if target:
                users.setdefault(target, set()).add(name)
    return users


def including_sources(header: str, tree: str, users: dict[str, set[str]]) -> set[str]:
    """Sources of the tree that include the header, directly or through other headers."""
    found: set[str] = set()
    seen = {header}
    todo = [header]
    while todo:
        for user in users.get(todo.pop(), ()):
            if user in seen:
                continue
            seen.add(user)
            if is_header(user):
                todo.append(user)
            else:
                found.add(user)
    return found


# Headers of these trees are parsed only through a source that includes them (HIP types, macros and flags come from it)
HIP_HEADER_PREFIXES = ("engine/backends/hip/", "engine/media/image/gpu/", "engine/models/mineru/gpu/")


def hip_headers(names: list[str]) -> list[str]:
    return [n for n in names if n.startswith(HIP_HEADER_PREFIXES)]


def shared_gpu_header(name: str) -> bool:
    return name.startswith(("engine/media/image/gpu/", "engine/models/mineru/gpu/"))
