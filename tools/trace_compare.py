#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Compares the intermediate tensors of two engines at the same positions, tensor by tensor.

Usage: trace_compare.py REF.bin OTHER.bin [--vs NOISE.bin]

The files hold records written by `llama-logits-dump --trace` and `tona-logits-dump --trace` (uint32 position, uint32
name length, name, uint32 count, count float32). Names are llama.cpp's cb names with the cache slot: `l_out-12`.
Per position and tensor it prints the relative L2 distance |a - b| / |b| (b = REF) in the order of the graph (the layer
outputs of the visits in execution order). With --vs, NOISE.bin is a second run of REF's engine, and the distance of
REF against it is the noise floor: the first tensor whose distance to OTHER is more than 3 times that floor is marked.
"""

import struct
import sys

import numpy as np

# Execution order of slots for Inkling-2-Mini: prelude 0-5, pass 1 of the core 6-17, passes 2 and 3 as slots 24-47,
# the tail 18-23
ORDER = [*range(6), *range(6, 18), *range(24, 48), *range(18, 24)]
KINDS = ["Qcur", "Kcur", "Vcur", "Rcur", "attn_out", "ffn_inp", "ffn_out", "l_out"]
FLOOR_FACTOR = 3.0


def load(path: str) -> dict[tuple[int, str], np.ndarray]:
    """Returns {(position, name): values}; the oracle's `result_norm-0` is stored as `result_norm`."""
    out: dict[tuple[int, str], np.ndarray] = {}
    with open(path, "rb") as f:
        data = f.read()
    off = 0
    while off < len(data):
        pos, n = struct.unpack_from("<II", data, off)
        off += 8
        name = data[off : off + n].decode()
        off += n
        (count,) = struct.unpack_from("<I", data, off)
        off += 4
        out[(pos, name.removesuffix("-0") if name.startswith("result_norm") else name)] = np.frombuffer(
            data, dtype="<f4", count=count, offset=off
        ).astype(np.float64)
        off += 4 * count
    return out


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def names() -> list[str]:
    return [f"{k}-{s}" for s in ORDER for k in KINDS] + ["result_norm"]


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    ref, other = load(argv[1]), load(argv[2])
    noise = load(argv[argv.index("--vs") + 1]) if "--vs" in argv else {}
    for pos in sorted({p for p, _ in ref}):
        print(f"position {pos}")
        marked = False
        for name in names():
            key = (pos, name)
            if key not in ref or key not in other:
                continue
            d = rel(other[key], ref[key])
            floor = rel(noise[key], ref[key]) if key in noise else float("nan")
            flag = ""
            if key in noise and not marked and d > FLOOR_FACTOR * max(floor, 1e-6):
                flag, marked = "  <-- first beyond the noise floor", True
            print(f"  {name:16s} {d:10.3e}  floor {floor:10.3e}{flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
