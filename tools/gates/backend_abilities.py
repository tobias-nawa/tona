#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Backend abilities: every optional function of the backend interface has a cell per backend, checked against the code.

`engine/core/backend.h` and `backend_facets.h` give a backend about fifty virtual functions with a default body. A
backend that does not override one inherits "no", and nobody sees the gap. data/contracts/backend_abilities.toml holds
a row per such function and a cell per backend class (one per platform and model): `yes`, or `no: <reason or #issue>`.

Red when: an override has no `yes`; a `yes` has no override; an optional function has no row, or a row names none; a
backend class is missing in the table or the table names one the code does not have; a `no` has no reason; the
generated table in docs/backends/abilities.md is out of date.

Usage: backend_abilities.py [--write]   (--write rewrites the generated table)
"""

import re
import sys
import tomllib
from pathlib import Path

from common import repo_root, report, strip_cpp_comments

CORE_FILES = ("engine/core/backend.h", "engine/core/backend_facets.h")
TABLE = "data/contracts/backend_abilities.toml"
DOC = "docs/backends/abilities.md"
BACKENDS_DIR = "engine/backends"
SOURCE_SUFFIXES = (".h", ".hpp", ".cpp", ".cu", ".hip", ".mm")

_VIRTUAL = re.compile(
    r"\bvirtual\b(?P<head>[^;{}]*?)\b(?P<name>\w+)\s*\((?P<args>[^;{}]*?)\)\s*(?:const\s*)?(?P<tail>=\s*0\s*;|\{)"
)
_DERIVED = re.compile(r"\b(?:class|struct)\s+(?P<name>\w+)\s*(?:final\s*)?:\s*(?:public\s+)?(?:\w+::)*Backend\b(?!\w)")
_OVERRIDE = re.compile(
    r"\b(?P<name>\w+)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?override\b(?P<body>\s*\{[^{}]*\})?"
)
# An override whose whole body refuses the call (`{ unsupported("MTP"); }`, `{ throw ...; }`) gives no ability
_STUB = re.compile(r"\{\s*(?:\w*unsupported\s*\([^;]*\)|throw\b[^;]*);\s*\}")


def optional_functions(root: Path) -> list[str]:
    """Names of the virtual functions with a default body in the backend interface, in file order."""
    names: list[str] = []
    for rel in CORE_FILES:
        code = strip_cpp_comments((root / rel).read_text(encoding="utf-8"))
        for m in _VIRTUAL.finditer(code):
            if m.group("tail") == "{" and "~" not in m.group("head") and m.group("name") not in names:
                names.append(m.group("name"))
    return names


def _body(code: str, start: int) -> str:
    """The text of the braces that open at the first `{` from `start`."""
    open_at = code.index("{", start)
    depth = 0
    for i in range(open_at, len(code)):
        depth += (code[i] == "{") - (code[i] == "}")
        if depth == 0:
            return code[open_at : i + 1]
    return code[open_at:]


def backend_classes(root: Path) -> dict[tuple[str, str], set[str]]:
    """(file, class name) of every class derived from Backend under engine/backends, with the functions it overrides
    for real (an override that only refuses the call does not count)."""
    found: dict[tuple[str, str], set[str]] = {}
    for path in sorted((root / BACKENDS_DIR).rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.suffix not in SOURCE_SUFFIXES or "/tests/" in rel or not path.is_file():
            continue
        code = strip_cpp_comments(path.read_text(encoding="utf-8", errors="replace"))
        for m in _DERIVED.finditer(code):
            body = _body(code, m.end())
            real = {
                o.group("name")
                for o in _OVERRIDE.finditer(body)
                if not _STUB.fullmatch((o.group("body") or "").strip())
            }
            found[(rel, m.group("name"))] = real
    return found


def _cell_problem(ability: str, backend: str, cell: object, overrides: bool) -> str | None:
    where = f"{TABLE}: ability {ability}, backend {backend}"
    if not isinstance(cell, str):
        return f"{where}: the cell is missing"
    if cell == "yes":
        return None if overrides else f"{where}: says yes but the class has no override of {ability}"
    if not cell.startswith("no:") or not cell[3:].strip():
        return f"{where}: write `yes`, or `no: <reason or #issue>` (got {cell!r})"
    return f"{where}: says no but the class overrides {ability}" if overrides else None


def check(root: Path) -> list[str]:
    table = tomllib.loads((root / TABLE).read_text(encoding="utf-8"))
    declared = {key: (v["file"], v["class"]) for key, v in table.get("backends", {}).items()}
    code_classes = backend_classes(root)
    problems = []
    for key, (file, name) in declared.items():
        if (file, name) not in code_classes:
            problems.append(f"{TABLE}: backend {key}: class {name} not found in {file}")
    for file, name in code_classes:
        if (file, name) not in declared.values():
            problems.append(
                f"{TABLE}: class {name} in {file} has no entry under [backends]; add it and a cell per ability"
            )
    functions = optional_functions(root)
    rows = table.get("abilities", {})
    problems += [f"{TABLE}: optional function {f} has no row [abilities.{f}]" for f in functions if f not in rows]
    problems += [
        f"{TABLE}: row [abilities.{r}] names no optional function of the interface" for r in rows if r not in functions
    ]
    for ability, cells in rows.items():
        for key, (file, name) in declared.items():
            overrides = ability in code_classes.get((file, name), set())
            problem = _cell_problem(ability, key, cells.get(key), overrides)
            problems += [problem] if problem else []
        problems += [f"{TABLE}: ability {ability}: unknown backend {k}" for k in cells if k not in declared]
    return problems


def render(root: Path) -> str:
    table = tomllib.loads((root / TABLE).read_text(encoding="utf-8"))
    keys = list(table["backends"])
    lines = [
        "# Backend abilities",
        "",
        f"Generated by `python3 tools/gates/backend_abilities.py --write` from `{TABLE}`. Do not edit.",
        "Every optional function of the backend interface (`engine/core/backend.h`, `backend_facets.h`) has a cell per",
        "backend class; the gate `backend-abilities` compares the table with the code. Linux and Windows builds of one",
        "backend use the same class.",
        "",
        "| Ability | " + " | ".join(keys) + " |",
        "|---|" + "---|" * len(keys),
    ]
    reasons: list[str] = []
    for ability, cells in table["abilities"].items():
        lines.append(f"| `{ability}` | " + " | ".join("yes" if cells[k] == "yes" else "no" for k in keys) + " |")
        grouped: dict[str, list[str]] = {}
        for k in keys:
            if cells[k] != "yes":
                grouped.setdefault(cells[k][3:].strip(), []).append(k)
        reasons += [f"- `{ability}`, {r}: {', '.join(ks)}" for r, ks in grouped.items()]
    return "\n".join([*lines, "", "## Reasons for no", "", *reasons, ""])


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = repo_root()
    problems = check(root)
    if not problems:
        want = render(root)
        if "--write" in args:
            (root / DOC).write_text(want, encoding="utf-8", newline="\n")
        elif not (root / DOC).is_file() or (root / DOC).read_text(encoding="utf-8") != want:
            problems.append(f"{DOC} is out of date: run python3 tools/gates/backend_abilities.py --write")
    hint = f"Fill the cells of {TABLE}: `yes` where the class overrides the function, else `no: <reason or #issue>`."
    return report("backend-abilities", problems, len(optional_functions(root)), hint)


if __name__ == "__main__":
    sys.exit(main())
