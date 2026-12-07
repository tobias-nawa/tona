#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Chunks the tracked text files of a checkout into embedding inputs, one JSON string per line.

A chunk is whole lines up to --max-chars characters with the file path as its first line (the format of the code search
queries, research/74). The first --files text files in path order are taken; research/, data/ and vendored code are
left out.
--rev reads the files of a commit instead of the work tree, so the corpus is the same on every machine.
Usage: scripts/embed_corpus.py [--repo DIR] [--rev COMMIT] [--files 1000] [--max-chars 1600] OUT.jsonl
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

SKIP_DIRS = ("research/", "data/", "engine/third_party/", "licenses/", "release/")
MAX_FILE_BYTES = 400_000


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True).stdout


def read_file(repo: Path, rev: str, name: str) -> bytes:
    return git(repo, "show", f"{rev}:{name}")


def tracked_text_files(repo: Path, rev: str) -> list[str]:
    out = git(repo, "ls-tree", "-r", "-z", "--name-only", rev)
    names = sorted(n for n in out.decode().split("\0") if n and not n.startswith(SKIP_DIRS))
    files = []
    for n in names:
        data = read_file(repo, rev, n)
        if len(data) > MAX_FILE_BYTES or b"\0" in data[:4096]:
            continue
        files.append(n)
    return files


def chunks_of(path: str, text: str, max_chars: int) -> list[str]:
    out, cur = [], ""
    for line in text.splitlines(keepends=True):
        if cur and len(cur) + len(line) > max_chars:
            out.append(f"{path}\n{cur}")
            cur = ""
        cur += line[:max_chars]
    if cur.strip():
        out.append(f"{path}\n{cur}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--files", type=int, default=1000)
    ap.add_argument("--max-chars", type=int, default=1600)
    ap.add_argument("out")
    a = ap.parse_args()
    repo = Path(a.repo)
    n_files, n_chunks = 0, 0
    with open(a.out, "w", encoding="utf-8") as f:
        for name in tracked_text_files(repo, a.rev):
            try:
                text = read_file(repo, a.rev, name).decode("utf-8")
            except UnicodeDecodeError:
                continue
            chunks = chunks_of(name, text, a.max_chars)
            if not chunks:
                continue
            n_files += 1
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
                n_chunks += 1
            if n_files >= a.files:
                break
    print(f"{n_files} files, {n_chunks} chunks", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
