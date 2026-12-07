# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Path mapping of the layout migration: loads `layout.toml` and maps old repository paths to new ones."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_LAYOUT = Path(__file__).with_name("layout.toml")


@dataclass(frozen=True)
class Rule:
    kind: str
    src: str
    dst: str
    stage: int
    cuda: bool
    fallback: bool
    pattern: re.Pattern[str] | None = None

    def apply(self, path: str) -> str | None:
        if self.kind == "prefix":
            return self.dst + path[len(self.src) :] if path.startswith(self.src) else None
        match = self.pattern.fullmatch(path) if self.pattern else None
        return match.expand(self.dst) if match else None


@dataclass
class Layout:
    rules: list[Rule]
    include_roots: list[str]
    new_roots: set[str]
    old_roots: set[str]
    skip: list[str]
    instruction_files: list[str]
    cmake_vars: dict[str, str]
    programs: dict[str, str] = field(default_factory=dict)
    stage: int = 99
    cuda_split: bool = False
    fallback_hits: set[str] = field(default_factory=set)
    dir_rules: list[dict] = field(default_factory=list)
    ambiguous_dirs: set[str] = field(default_factory=set)

    def _active(self) -> list[Rule]:
        return [r for r in self.rules if r.stage <= self.stage and (self.cuda_split or not r.cuda)]

    def map_file(self, path: str) -> str:
        """New path of a file; the path itself when no rule matches."""
        for rule in self._active():
            new = rule.apply(path)
            if new is not None:
                if rule.fallback:
                    self.fallback_hits.add(path)
                return new
        return path

    def map_dir(self, path: str) -> str:
        """New path of a directory (trailing slash kept), from the `[[dir]]` table; unchanged when it has no entry."""
        probe = path if path.endswith("/") else path + "/"
        for entry in self.dir_rules:
            if probe.startswith(entry["from"]) and (self.cuda_split or not entry.get("cuda")):
                if entry.get("ambiguous"):
                    self.ambiguous_dirs.add(probe)
                new = entry["to"] + probe[len(entry["from"]) :]
                return new if path.endswith("/") else new.rstrip("/")
        return path

    def skipped(self, path: str) -> bool:
        return any(path.startswith(prefix) for prefix in self.skip)

    def instruction(self, path: str) -> bool:
        name = path.rsplit("/", 1)[-1]
        return any(path.startswith(e) if e.endswith("/") else e in (name, path) for e in self.instruction_files)

    def stale_pattern(self) -> re.Pattern[str]:
        """A reference to a directory that only exists in the old layout."""
        return re.compile(r"(?<![\w-])engine/(?:" + "|".join(sorted(self.old_roots)) + ")/")

    def rename_programs(self, text: str) -> str:
        """Old program names (`[programs]`) replaced by the new ones, as whole words."""
        if not self.programs:
            return text
        names = "|".join(re.escape(n) for n in sorted(self.programs, key=len, reverse=True))
        return re.sub(rf"(?<![\w-])({names})(?![\w-])", lambda m: self.programs[m.group(1)], text)

    def unmapped(self, path: str) -> bool:
        """A file below engine/ that no rule covers and whose top directory is not part of the target layout."""
        parts = path.split("/")
        if len(parts) < 3 or parts[0] != "engine" or self.map_file(path) != path:
            return False
        return parts[1] not in self.new_roots


def load(path: Path = DEFAULT_LAYOUT, stage: int = 99, cuda_split: bool = False) -> Layout:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    rules = []
    for raw in data["rule"]:
        kind = raw.get("kind", "regex")
        rules.append(
            Rule(
                kind=kind,
                src=raw["from"],
                dst=raw["to"],
                stage=raw.get("stage", 1),
                cuda=raw.get("cuda", False),
                fallback=raw.get("fallback", False),
                pattern=re.compile(raw["from"]) if kind == "regex" else None,
            )
        )
    return Layout(
        rules=rules,
        include_roots=data["include_roots"],
        new_roots=set(data["new_roots"]),
        old_roots=set(data["old_roots"]),
        skip=data["skip"],
        instruction_files=data["instruction_files"],
        dir_rules=data.get("dir", []),
        cmake_vars=data["cmake_vars"],
        programs=data.get("programs", {}),
        stage=stage,
        cuda_split=cuda_split,
    )


def fixed_point_errors(layout: Layout, paths: list[str]) -> list[str]:
    """Idempotence of the table: a new path must map to itself, else a second run moves files again."""
    errors = []
    for path in paths:
        new = layout.map_file(path)
        if layout.map_file(new) != new:
            errors.append(f"{path} -> {new} -> {layout.map_file(new)}")
    return errors


def collisions(layout: Layout, paths: list[str]) -> list[str]:
    seen: dict[str, str] = {}
    out = []
    for path in paths:
        new = layout.map_file(path)
        if new in seen and seen[new] != path:
            out.append(f"{seen[new]} and {path} both map to {new}")
        seen[new] = path
    return out


def directory_sizes(paths: list[str], limit: int) -> list[str]:
    """Directories with more than `limit` files directly inside (decision D6)."""
    counts: dict[str, int] = {}
    for path in paths:
        counts[path.rsplit("/", 1)[0]] = counts.get(path.rsplit("/", 1)[0], 0) + 1
    return [f"{d}: {n} files" for d, n in sorted(counts.items()) if n > limit]
