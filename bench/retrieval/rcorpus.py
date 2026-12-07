# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The corpus of the retrieval yardstick: the text files of one commit, cut into chunks.

Everything here reads git only; nothing is written. The token counter is a parameter so that a dense arm can cut
chunks by the tokenizer of its embedder; the default counts words and punctuation marks (an approximation, named in
every measurement file).
"""

import re
import subprocess
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_BYTES = 256 * 1024  # larger files are generated tables and dumps, not something a person searches by meaning
SKIP_SUFFIX = (".log", ".out", ".jsonl")  # raw run output
PIECE = re.compile(r"\w+|[^\w\s]")


def git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def resolve(rev: str) -> str:
    return git("rev-parse", "--verify", rev + "^{commit}").decode().strip()


def read_blobs(commit: str, paths: list[str]) -> dict[str, bytes]:
    """Contents of the given paths at a commit, through one `git cat-file --batch`."""
    request = "".join(f"{commit}:{p}\n" for p in paths).encode()
    out = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "--batch"], input=request, check=True, capture_output=True
    ).stdout
    blobs: dict[str, bytes] = {}
    pos = 0
    for path in paths:
        end = out.index(b"\n", pos)
        header = out[pos:end].split()
        if len(header) < 3 or header[1] != b"blob":
            pos = end + 1
            continue
        size = int(header[2])
        blobs[path] = out[end + 1 : end + 1 + size]
        pos = end + 1 + size + 1
    return blobs


def load_corpus(commit: str) -> dict[str, str]:
    """path -> text of every tracked text file at the commit that passes the size and suffix rules."""
    names = [n for n in git("ls-tree", "-r", "--name-only", "-z", commit).decode().split("\0") if n]
    names = [n for n in names if not n.endswith(SKIP_SUFFIX)]
    texts: dict[str, str] = {}
    for path, data in read_blobs(commit, names).items():
        if len(data) > MAX_BYTES or b"\0" in data[:8192]:
            continue
        try:
            texts[path] = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
    return texts


def count_pieces(text: str) -> int:
    return len(PIECE.findall(text))


def split_long_lines(text: str, target: int, count: Callable[[str], int]) -> tuple[list[str], list[int]]:
    """Lines of `text` with their token sizes; a line over `target` becomes equal character pieces."""
    lines: list[str] = []
    sizes: list[int] = []
    for line in text.splitlines():
        size = count(line)
        parts = -(-size // target) if size > target else 1
        step = -(-len(line) // parts)
        for i in range(parts):
            piece = line[i * step : (i + 1) * step] if parts > 1 else line
            lines.append(piece)
            sizes.append(count(piece) if parts > 1 else size)
    return lines, sizes


def chunk_text(text: str, target: int, overlap: int, count: Callable[[str], int] = count_pieces) -> list[str]:
    """Line windows of about `target` tokens; each window starts `overlap` tokens before the end of the last one.

    A line longer than `target` is cut into equal character pieces of about `target` tokens first: one data line can
    hold 50k tokens, and a chunk must fit the encoders (39 of 32,783 chunks exceeded 1024 tokens before the cut).
    """
    lines, sizes = split_long_lines(text, target, count)
    chunks: list[str] = []
    start = 0
    while start < len(lines):
        end, total = start, 0
        while end < len(lines) and (total + sizes[end] <= target or end == start):
            total += sizes[end]
            end += 1
        chunks.append("\n".join(lines[start:end]))
        if end >= len(lines):
            break
        back, kept = end, 0
        while back > start + 1 and kept + sizes[back - 1] <= overlap:
            back -= 1
            kept += sizes[back]
        start = back if back > start else end
    return [c for c in chunks if c.strip()]


def chunk_corpus(
    texts: dict[str, str], target: int, overlap: int, count: Callable[[str], int] = count_pieces
) -> tuple[list[str], list[str]]:
    """(chunk texts, file path of each chunk), files in path order."""
    chunks: list[str] = []
    owners: list[str] = []
    for path in sorted(texts):
        for chunk in chunk_text(texts[path], target, overlap, count):
            chunks.append(chunk)
            owners.append(path)
    return chunks, owners
