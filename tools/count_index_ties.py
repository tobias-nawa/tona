#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""How often the block selection of the indexer (Coder, Qwen4) is decided by an exact tie of scores.

`tona-logits-dump MODEL.gguf IDS.txt OUT.bin --oracle --last 1 --trace TRACE.bin --trace-pos P[,P...]` writes, among
others, `index_gap-L` per layer: the score of the last selected block minus the best unselected one, relative to the
top score. A gap of exactly 0 means the choice at the boundary was a tie, and the answer depends on the tie rule (lower
block index first). The positions must lie past the point where the selection starts (pool of more blocks than the
selection width). Standard library only.

Usage: count_index_ties.py TRACE.bin [TRACE.bin ...]   prints per position and in total: layers, ties, smallest gap
"""

import array
import struct
import sys


def records(path: str):
    """(position, name, values) of every record of a trace file (uint32 position, uint32 name length, name, uint32
    count, count float32; the format of `tona-logits-dump --trace`)."""
    with open(path, "rb") as f:
        buf = f.read()
    at = 0
    while at < len(buf):
        pos, n = struct.unpack_from("<II", buf, at)
        name = buf[at + 8 : at + 8 + n].decode()
        (count,) = struct.unpack_from("<I", buf, at + 8 + n)
        values = array.array("f")
        values.frombytes(buf[at + 12 + n : at + 12 + n + 4 * count])
        yield pos, name, values
        at += 12 + n + 4 * count


def main(paths: list[str]) -> int:
    per_pos: dict[int, list[float]] = {}
    for path in paths:
        for pos, name, values in records(path):
            if name.startswith("index_gap-"):
                per_pos.setdefault(pos, []).append(values[0])
    if not per_pos:
        print("no index_gap records: trace a Coder or Qwen4 model past the start of the selection", file=sys.stderr)
        return 2
    layers = ties = 0
    for pos in sorted(per_pos):
        gaps = per_pos[pos]
        zero = sum(g == 0 for g in gaps)
        layers, ties = layers + len(gaps), ties + zero
        print(f"position {pos}: {len(gaps)} layers, {zero} ties, smallest gap {min(gaps):.3e}")
    print(f"total: {layers} layers, {ties} ties ({100 * ties / layers:.2f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
