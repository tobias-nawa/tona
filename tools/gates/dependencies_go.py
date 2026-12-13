# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Go module dependency parser for tools/gates/dependencies.py (go.mod and go.sum)."""

import re
from pathlib import Path

GO_MOD_PATH = re.compile(r"^[a-z0-9][\w.\-]*\.[a-z]{2,}/\S+$")
GO_BLOCK_OPEN = re.compile(r"^(require|replace|exclude|retract|tool)\s*\((.*)$")
GO_SINGLE_LINE = re.compile(r"^(require|replace)\s+(.+)$")


def _parse_go_require(body: str) -> tuple[str, str] | None:
    parts = [p.strip('"') for p in body.split()]
    if len(parts) >= 2 and GO_MOD_PATH.match(parts[0]) and parts[1].startswith("v"):
        return parts[0], parts[1]
    return None


def _parse_go_replace(name: str, body: str, sums: str) -> tuple[str | None, tuple[str, str | None] | None, str | None]:
    lhs, sep, rhs = body.partition("=>")
    if not sep:
        return None, None, f"{name}: malformed replace directive `{body}`"
    old_parts = [p.strip('"') for p in lhs.strip().split()]
    new_parts = [p.strip('"') for p in rhs.strip().split()]
    if not old_parts or len(new_parts) != 2:
        return None, None, f"{name}: unpinned or local path replace directive `{body}`"
    target_mod, target_ver = new_parts[0], new_parts[1]
    if target_mod.startswith((".", "/")) or not GO_MOD_PATH.match(target_mod) or not target_ver.startswith("v"):
        return None, None, f"{name}: unpinned or local path replace directive `{body}`"
    old_ver = old_parts[1] if len(old_parts) >= 2 else None
    prob = (
        None
        if f"{target_mod} {target_ver} h1:" in sums
        else f"{name}: replacement `{target_mod} {target_ver}` has no hash in go.sum"
    )
    return target_mod, (old_parts[0], old_ver), prob


def _record_go_entry(kind: str, entry: str, requires: list[tuple[str, str]], replaces: list[str]) -> None:
    entry = entry.strip()
    if not entry:
        return
    if kind == "require" and (req := _parse_go_require(entry)):
        requires.append(req)
    elif kind == "replace":
        replaces.append(entry)


def _check_go_mod(
    name: str, requires: list[tuple[str, str]], replaces: list[str], sums: str
) -> tuple[list[str], list[str]]:
    names, problems = [], []
    replaced: set[tuple[str, str | None]] = set()
    for body in replaces:
        target_mod, old_key, prob = _parse_go_replace(name, body, sums)
        if target_mod:
            names.append(target_mod)
        if old_key:
            replaced.add(old_key)
        if prob:
            problems.append(prob)
    for module, version in requires:
        names.append(module)
        is_replaced = (module, version) in replaced or (module, None) in replaced
        if not is_replaced and f"{module} {version} h1:" not in sums:
            problems.append(f"{name}: `{module} {version}` has no hash in go.sum")
    return names, problems


def go_mod_file(name: str, text: str, root: Path) -> tuple[list[str], list[str]]:
    """Required and replaced modules of a go.mod and whether go.sum next to it pins each by hash."""
    sum_path = root / Path(name).parent / "go.sum"
    sums = sum_path.read_text(encoding="utf-8") if sum_path.is_file() else ""
    requires: list[tuple[str, str]] = []
    replaces: list[str] = []
    block: str | None = None
    for raw in text.splitlines():
        stripped = raw.split("//", 1)[0].strip()
        if not stripped:
            continue
        if block is not None:
            if ")" in stripped:
                _record_go_entry(block, stripped.split(")", 1)[0], requires, replaces)
                block = None
            else:
                _record_go_entry(block, stripped, requires, replaces)
            continue
        if match := GO_BLOCK_OPEN.match(stripped):
            kind, rest = match.group(1), match.group(2)
            if ")" in rest:
                _record_go_entry(kind, rest.split(")", 1)[0], requires, replaces)
            else:
                _record_go_entry(kind, rest, requires, replaces)
                block = kind
        elif match := GO_SINGLE_LINE.match(stripped):
            _record_go_entry(match.group(1), match.group(2), requires, replaces)
    return _check_go_mod(name, requires, replaces, sums)
