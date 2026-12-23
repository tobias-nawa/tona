#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Paired nll difference of two settings on the same text, with a block bootstrap interval.

Inputs are the files of tona-check with TONA_CHECK_NLL (prefill) or TONA_CHECK_NLL_DECODE (decode): one line
"position nll" per token. Prints the mean of B minus A and its 95% interval over blocks of 64 tokens (1,000
resamples, seed 1), the method of research/measurements/2026-12-05-hip-prefill-all-models-9060xt.md.

    tools/nll_pair.py A.nll B.nll
"""

import random
import sys

BLOCK = 64
RESAMPLES = 1000
SEED = 1


def read(path: str) -> list[float]:
    with open(path, encoding="utf-8") as f:
        return [float(line.split()[1]) for line in f if line.strip()]


def interval(diff: list[float]) -> tuple[float, float]:
    blocks = max(1, len(diff) // BLOCK)
    sums = [sum(diff[b * BLOCK : (b + 1) * BLOCK]) for b in range(blocks)]
    rng = random.Random(SEED)
    means = sorted(sum(rng.choice(sums) for _ in range(blocks)) / (blocks * BLOCK) for _ in range(RESAMPLES))
    return means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    a, b = read(sys.argv[1]), read(sys.argv[2])
    if len(a) != len(b):
        print(f"the files differ in length: {len(a)} against {len(b)}", file=sys.stderr)
        return 2
    diff = [y - x for x, y in zip(a, b, strict=True)]
    lo, hi = interval(diff)
    print(f"{len(diff)} tokens; mean nll A {sum(a) / len(a):.5f}, B {sum(b) / len(b):.5f}")
    print(
        f"B minus A: mean {sum(diff) / len(diff):+.5f}, "
        f"95% interval over blocks of {BLOCK} tokens [{lo:+.5f}, {hi:+.5f}]"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
