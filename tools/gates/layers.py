# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Layer gate: every `#include "..."` and `#include <...>` of the engine follows the module table engine/layers.toml.

Usage: layers.py [FILE...]  (no arguments: all tracked files)

An include names a file relative to engine/ ("core/backend.h") or to the including file's directory. Includes that
resolve to no file under engine/ (the standard library, the toolchain, the installer, generated files) are not checked,
nor is engine/third_party/. The table and its rules are explained at its top. There is no exception list: move the file
or the include, or change the table in a reviewed pull request.
"""

import re
import sys
import tomllib
from pathlib import Path

from common import fail_if_empty, gate_files, repo_root, report, strip_cpp_comments

SUFFIXES = (".cpp", ".h", ".hpp", ".hip", ".cu", ".mm", ".metal", ".inc")
TABLE = "engine/layers.toml"
INCLUDE = re.compile(r'^\s*#\s*include\s*(?:"([^"]+)"|<([^>]+)>)', re.M)


def strip_comments(text: str) -> str:
    return strip_cpp_comments(text)


def key_matches(key: str, parts: list[str]) -> bool:
    names = key.split("/")
    return len(names) <= len(parts) and all(n in ("*", p) for n, p in zip(names, parts, strict=False))


def rank(key: str) -> tuple[int, int]:
    """Longer keys first; at equal length a named directory before `*`."""
    names = key.split("/")
    return len(names), sum(n != "*" for n in names)


def module_of(path: str, keys: list[str]) -> tuple[str, str] | None:
    """(key, module) of a path below engine/: the longest matching key, `*` filled in with the directory name."""
    parts = path.split("/")[:-1]
    best = None
    for key in keys:
        if key_matches(key, parts) and (best is None or rank(key) > rank(best)):
            best = key
    if best is None:
        return None
    return best, "/".join(parts[: len(best.split("/"))])


def allowed(own: str, target: str, entries: list[str], test: bool) -> bool:
    if target == own or (test and target == "testing"):
        return True
    parts = target.split("/")
    return any(len(e.split("/")) == len(parts) and key_matches(e, parts) for e in entries)


def resolve(root: Path, path: str, name: str, *, relative: bool = True) -> str | None:
    """The file below engine/ that an include names, or None."""
    bases = (Path(path).parent, Path("engine")) if relative else (Path("engine"),)
    for base in bases:
        cand = (base / name).as_posix()
        if (root / cand).is_file():
            parts = []
            for p in cand.split("/"):
                if p == "..":
                    if not parts:
                        return None
                    parts.pop()
                elif p != ".":
                    parts.append(p)
            cand = "/".join(parts)
            return cand if cand.startswith("engine/") else None
    return None


def file_problems(root: Path, path: str, text: str, table: dict[str, list[str]]) -> list[str]:
    rel = path.removeprefix("engine/")
    own = module_of(rel, list(table))
    if own is None:
        return [f"{path}: in no module of {TABLE}"]
    key, module = own
    test = "/tests/" in f"/{rel}"
    problems = []
    code = strip_comments(text)
    for m in INCLUDE.finditer(code):
        inc = m.group(1) or m.group(2)
        target = resolve(root, path, inc, relative=m.group(1) is not None)
        if target is None or target.startswith("engine/third_party/"):
            continue
        found = module_of(target.removeprefix("engine/"), list(table))
        other = found[1] if found else "?"
        if found is None or not allowed(module, other, table[key], test):
            line = code.count("\n", 0, m.start()) + 1
            problems.append(f"{path}:{line}: {module} includes {inc} ({other}), not in its row of {TABLE}")
    return problems


def main() -> int:
    root = repo_root()
    table = tomllib.loads((root / TABLE).read_text(encoding="utf-8"))["layers"]
    files, explicit = gate_files(sys.argv[1:], SUFFIXES)
    files = [f for f in files if f.startswith("engine/") and not f.startswith("engine/third_party/")]
    if not explicit:
        fail_if_empty(files, "layers")
    problems = []
    checked = 0
    for f in files:
        path = root / f
        if not path.is_file():
            continue
        checked += 1
        problems += file_problems(root, f, path.read_text(encoding="utf-8", errors="replace"), table)
    return report("layers", problems, checked, f"Include only what the module's row of {TABLE} lists.")


if __name__ == "__main__":
    sys.exit(main())
