#!/usr/bin/env python3 -I
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Writes a pool of source files for run.py from source trees: corpus.py OUT ROOT [ROOT ...] [--max-mb N] [--force].
Each file becomes a unit '// ===== path =====' + content. 6 MB of code are about 1.9 M tokens."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import haystack

EXTS = {".cpp", ".h", ".hpp", ".c", ".hip", ".py", ".sh", ".cs", ".ts", ".go", ".rs", ".js", ".cc"}


def check_args(out: Path, roots: list[str], force: bool) -> str | None:
    """Why the call must not write, or None. A shell glob such as `bench/needle/*.py` puts a source file into OUT and
    more files into ROOT; without these checks the empty pool overwrote that source file (#52)."""
    if out.suffix in EXTS:
        return f"OUT {out} has a source extension; the pool is a text file (e.g. work/needle-pool.txt)"
    if out.exists() and not force:
        return f"OUT {out} exists; pass --force to replace it"
    not_dirs = [r for r in roots if not Path(r).is_dir()]
    if not_dirs:
        return f"ROOT must be a directory: {', '.join(not_dirs)}"
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="pool file to write")
    ap.add_argument("roots", nargs="+", help="source trees to read")
    ap.add_argument("--max-mb", type=int, default=8, help="stop after this many MB of source (default 8)")
    ap.add_argument("--force", action="store_true", help="replace an existing OUT")
    a = ap.parse_args(argv)
    err = check_args(a.out, a.roots, a.force)
    if err:
        print(f"corpus.py: {err}", file=sys.stderr)
        return 2
    text = haystack.pool_from_roots(a.roots, EXTS, a.max_mb * 1_000_000)
    if not text:
        print("corpus.py: no source file found under the roots; nothing written", file=sys.stderr)
        return 2
    a.out.write_text(text)
    print(f"{len(haystack.split_pool(text))} files, {len(text)} characters")
    return 0


if __name__ == "__main__":
    sys.exit(main())
