#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Cross-file code duplication gate within module boundaries.

Usage: duplication.py [FILE...]  (no arguments: all tracked source files under engine/, installer/, app/)

Uses a sliding-window normalized line-hash detector (MIN_DUP_LINES = 25 non-trivial normalized lines) within each
module boundary so copy-pasted blocks are caught without forcing isolated backends or model modules to couple
(respecting engine/layers.toml and AGENTS.md Rule 1).
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

from common import EXCLUDED_PREFIXES, fail_if_empty, gate_files, repo_root, report

_CMT_RE = re.compile(
    r'R"(?P<raw>[^()\\\s]{0,16})\([\s\S]*?\)(?P=raw)"'
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r"|'(?:\\[\s\S]|[^'\\])*'"
    r"|`[^`]*`"
    r"|(?P<cmt>//[^\n]*|/\*[\s\S]*?\*/)"
)
_WS_RE = re.compile(r"\s+")

MIN_DUP_LINES = 25
DUP_SUFFIXES = (".cpp", ".h", ".hpp", ".hip", ".cu", ".mm", ".metal", ".go", ".js")
GENERATED_RE = re.compile(r"(?:^|/)(?:quant_tables\.h|unicode_tables\.h|mtp_vocab\w*\.inc)$")
ISA_VARIANT_RE = re.compile(r"_(avx2|avx512|neon|sve)$")
SKIP_PREFIXES = ("#include", "import ", "package ", "using ")
LONE_BRACES = frozenset({"{", "}", "};", "},"})


def _engine_module(rel: str, parts: list[str]) -> str | None:
    if rel.startswith("engine/backends/"):
        # Each backend (hip/cuda/metal/cpu) and each per-model folder (layers.toml) is an isolated module.
        if len(parts) >= 6 and parts[3] == "models":
            return "/".join(parts[:5])
        return "/".join(parts[:3]) if len(parts) >= 4 else None
    if rel.startswith("engine/models/") and len(parts) >= 4:
        return "/".join(parts[:3])
    if rel.startswith("engine/cpu/"):
        # Separate ISA compilation units (e.g. -march=x86-64-v3 vs -mavx512f) cannot share intrinsics code.
        m = ISA_VARIANT_RE.search(Path(rel).stem)
        return f"engine/cpu:{m.group(1)}" if m else "engine/cpu"
    return "/".join(parts[:2]) if len(parts) >= 3 else None


def module_of(rel: str) -> str | None:
    """Return the module boundary key for rel, or None when excluded from duplication checks."""
    if rel.startswith(EXCLUDED_PREFIXES) or not rel.endswith(DUP_SUFFIXES):
        return None
    if "/tests/" in rel or rel.endswith(("_test.go", "_test.cpp")) or GENERATED_RE.search(rel):
        return None
    if rel.startswith("engine/"):
        return _engine_module(rel, rel.split("/"))
    if rel.startswith("installer/"):
        return "installer"
    for prefix in ("app/web/js/", "app/internal/", "app/parse/", "app/cmd/"):
        if rel.startswith(prefix):
            return prefix.rstrip("/")
    return None


def normalize_source(src: str) -> list[tuple[int, str]]:
    """Strip comments and return (1-based line, normalized text) for non-trivial code lines."""
    code = _CMT_RE.sub(
        lambda m: ("\n" * m.group(0).count("\n") or " ") if m.group("cmt") is not None else m.group(0),
        src,
    )
    out: list[tuple[int, str]] = []
    for idx, raw in enumerate(code.splitlines(), 1):
        line = _WS_RE.sub(" ", raw).strip()
        if not line or line in LONE_BRACES or line.startswith(SKIP_PREFIXES):
            continue
        out.append((idx, line))
    return out


def _extend_match(a: list[str], b: list[str], i: int, j: int, min_lines: int) -> int:
    k = min_lines
    while i + k < len(a) and j + k < len(b) and a[i + k] == b[j + k]:
        k += 1
    return k


def check_module(
    mod: str, file_lines: dict[str, list[tuple[int, str]]], selected: set[str] | None, min_lines: int = MIN_DUP_LINES
) -> list[str]:
    """Find cross-file duplicate blocks of at least min_lines normalized lines inside one module."""
    seen: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
    texts = {f: [line for _, line in rows] for f, rows in file_lines.items()}
    reported: set[tuple[str, str]] = set()
    problems: list[str] = []
    for rel in sorted(file_lines):
        rows = file_lines[rel]
        lines = texts[rel]
        if len(lines) < min_lines:
            continue
        for i in range(len(lines) - min_lines + 1):
            win = tuple(lines[i : i + min_lines])
            h = hash(win)
            for other, o_idx, o_line in seen.get(h, ()):
                if other == rel or (other, rel) in reported:
                    continue
                if tuple(texts[other][o_idx : o_idx + min_lines]) != win:
                    continue
                if selected is not None and rel not in selected and other not in selected:
                    continue
                reported.add((other, rel))
                span = _extend_match(texts[other], lines, o_idx, i, min_lines)
                problems.append(
                    f"{other}:{o_line} <-> {rel}:{rows[i][0]}: {span} duplicated normalized lines in `{mod}`"
                )
            seen[h].append((rel, i, rows[i][0]))
    return problems


def check_repo(root: Path, argv: list[str] | None = None, min_lines: int = MIN_DUP_LINES) -> tuple[list[str], int]:
    all_files, _ = gate_files([], DUP_SUFFIXES)
    selected: set[str] | None = None
    if argv:
        explicit_files, _ = gate_files(argv, DUP_SUFFIXES)
        selected = set(explicit_files)
    by_mod: dict[str, dict[str, list[tuple[int, str]]]] = defaultdict(dict)
    checked = 0
    for rel in all_files:
        mod = module_of(rel)
        if mod is None:
            continue
        path = root / rel
        if not path.is_file():
            continue
        checked += 1
        by_mod[mod][rel] = normalize_source(path.read_text(encoding="utf-8", errors="replace"))
    problems: list[str] = []
    for mod in sorted(by_mod):
        if len(by_mod[mod]) >= 2:
            problems.extend(check_module(mod, by_mod[mod], selected, min_lines=min_lines))
    return sorted(problems), checked


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = repo_root()
    problems, checked = check_repo(root, args)
    if not args:
        fail_if_empty(["x"] if checked else [], "duplication")
    return report(
        "duplication",
        problems,
        checked,
        f"Extract shared logic instead of duplicating >= {MIN_DUP_LINES} normalized lines within a module.",
    )


if __name__ == "__main__":
    sys.exit(main())
