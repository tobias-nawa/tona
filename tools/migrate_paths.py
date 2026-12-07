#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Moves the repository to the target layout and rewrites every reference, on a branch or on main.

Usage:
  migrate_paths.py                        move files and rewrite references (idempotent)
  migrate_paths.py --moves-only           `git mv` only (the commit that changes no content)
  migrate_paths.py --rewrite-only --from-rev REV
                                          rewrite references after a moves-only commit; REV is the commit before it
  migrate_paths.py --check                exit 1 when an old path, an old reference or an oversized directory remains
  migrate_paths.py --dry-run              print what would change, touch nothing
  --cuda-split                            split the flat engine/backend/cuda/ of the CUDA branches per model
  --stage N                               apply only rules up to stage N (stage 2 = chat formats move to models/)
  --no-format                             leave the rewritten sources unformatted (default: the pinned clang-format
                                          of pre-commit sorts the rewritten includes)

Run it after `git merge origin/main` on a branch. Files it cannot place, directory references without a single target
and includes that resolve nowhere are printed at the end: those need a human. The mapping is tools/migrate/layout.toml.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.migrate import cmake_split, rules
from tools.migrate.rewrite import Context, rewrite_text

DIR_LIMIT = 60
FORMATTED = {".cpp", ".h", ".hpp", ".hip", ".cu", ".mm", ".metal"}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def list_files() -> list[str]:
    tracked = git("ls-files").splitlines()
    untracked = git("ls-files", "-o", "--exclude-standard").splitlines()
    return sorted({p for p in tracked + untracked if Path(p).is_file()})


def rename_origins(rev: str | None) -> dict[str, str]:
    """new path -> old path of every file git sees as renamed since `rev`."""
    if not rev:
        return {}
    out = {}
    for line in git("diff", "--name-status", "-M", rev, "HEAD").splitlines():
        parts = line.split("\t")
        if parts[0].startswith("R"):
            out[parts[2]] = parts[1]
    return out


def read_text(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def rewrite_all(files: list[str], ctx: Context, write: bool) -> list[str]:
    changed = []
    for path in files:
        if ctx.layout.skipped(ctx.old_of(path)) or ctx.layout.instruction(ctx.old_of(path)):
            continue
        text = read_text(path)
        if text is None:
            continue
        new = rewrite_text(path, text, ctx)
        if new != text:
            changed.append(path)
            if write:
                Path(path).write_text(new, encoding="utf-8")
    return changed


def format_sources(paths: list[str]) -> None:
    """Formats the rewritten files with the repository's pinned formatters (pre-commit hooks clang-format-fix and
    ruff-format-fix): sorted includes, and lines that the longer paths pushed past the limit."""
    existing = [p for p in paths if Path(p).exists()]
    for hook, suffixes in (("clang-format-fix", FORMATTED), ("ruff-format-fix", {".py"})):
        files = [p for p in existing if Path(p).suffix in suffixes]
        if not files:
            continue
        try:
            subprocess.run(
                ["pre-commit", "run", hook, "--hook-stage", "manual", "--files", *files],
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError:
            print("pre-commit not found: run `just fmt` on the rewritten files", file=sys.stderr)
            return


def move_all(files: list[str], ctx: Context, dry_run: bool) -> list[tuple[str, str]]:
    tracked = set(git("ls-files").splitlines())
    moves = []
    for path in files:
        target = ctx.layout.map_file(ctx.old_of(path))
        if target == path:
            continue
        moves.append((path, target))
        if dry_run:
            continue
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        if path in tracked:
            git("mv", path, target)
        else:
            Path(path).rename(target)
    return moves


def check(files: list[str], ctx: Context) -> list[str]:
    errors = [f"old path: {p}" for p in files if ctx.layout.map_file(ctx.old_of(p)) != p]
    errors += [f"rewrite pending: {p}" for p in rewrite_all(files, ctx, write=False)]
    leftover = ctx.layout.stale_pattern()
    for path in files:
        text = None if ctx.layout.skipped(path) or ctx.layout.instruction(path) else read_text(path)
        if text and leftover.search(text):
            errors.append(f"old reference engine/<old dir>/: {path}")
    engine = [p for p in files if p.startswith("engine/") and "third_party" not in p]
    errors += [f"directory too large: {d}" for d in rules.directory_sizes(engine, DIR_LIMIT)]
    errors += [f"unmapped: {p}" for p in files if ctx.layout.unmapped(p)]
    return errors


def report(files: list[str], ctx: Context) -> None:
    unmapped = [p for p in files if ctx.layout.unmapped(p)]
    stale = ctx.layout.stale_pattern()
    instructions = [p for p in files if ctx.layout.instruction(p) and stale.search(read_text(p) or "")]
    fallback = sorted(p for p in ctx.layout.fallback_hits if p in files or p.endswith("(dir)"))
    for title, items in (
        ("unmapped files (need a rule)", unmapped),
        ("instruction files with old paths (the maintainer edits them, see the draft)", instructions),
        ("mapped by a fallback rule (check the target)", fallback),
        ("references without a single target", sorted(ctx.flagged)),
        ("includes that resolve nowhere (generated or third-party)", sorted(ctx.unresolved)[:40]),
    ):
        if items:
            print(f"\n{title}: {len(items)}")
            for item in items:
                print(f"  {item}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--moves-only", action="store_true")
    ap.add_argument("--rewrite-only", action="store_true")
    ap.add_argument("--from-rev")
    ap.add_argument("--cuda-split", action="store_true")
    ap.add_argument("--stage", type=int, default=99)
    ap.add_argument("--no-format", action="store_true")
    ap.add_argument("--layout", type=Path, default=rules.DEFAULT_LAYOUT)
    ap.add_argument(
        "--split-cmake",
        metavar="BASE..BRANCH",
        help="first append the lines BRANCH added to engine/CMakeLists.txt since BASE to the module files (R7)",
    )
    args = ap.parse_args(argv)
    if args.rewrite_only and args.moves_only:
        ap.error("--moves-only and --rewrite-only exclude each other")
    root = git("rev-parse", "--show-toplevel").strip()
    os.chdir(root)
    layout = rules.load(args.layout, args.stage, args.cuda_split)
    files = list_files()
    origin = rename_origins(args.from_rev)
    known = set(files) | set(origin.values())
    if args.split_cmake:
        known |= set(git("ls-tree", "-r", "--name-only", args.split_cmake.split("..")[0]).splitlines())
    ctx = Context(layout, known, origin)
    current = sorted(ctx.old_of(f) for f in files)
    problems = rules.fixed_point_errors(layout, sorted(ctx.known)) + rules.collisions(layout, current)
    if problems:
        print("the mapping is not idempotent or collides:\n  " + "\n  ".join(problems[:20]), file=sys.stderr)
        return 2
    if args.check:
        errors = check(files, ctx)
        print("\n".join(errors[:200]))
        return 1 if errors else 0
    if args.split_cmake:
        base, branch = args.split_cmake.split("..")
        print("\n".join(cmake_split.split(base, branch, ctx)))
    changed = []
    if not args.moves_only:
        changed = rewrite_all(files, ctx, write=not args.dry_run)
        print(f"rewrote {len(changed)} files")
    if not args.rewrite_only:
        moves = move_all(files, ctx, args.dry_run)
        print(f"moved {len(moves)} files")
    if changed and not args.dry_run and not args.no_format:
        format_sources([layout.map_file(ctx.old_of(p)) for p in changed])
    report(files, ctx)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
