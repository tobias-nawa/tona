#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Compares two embedding files ({"i", "embedding"} per line) by cosine similarity, or with --ids two token id files
({"i", "ids"} per line) by equality.
Usage: scripts/embed_compare.py A.jsonl B.jsonl [--min-cos 0.999]   |   scripts/embed_compare.py --ids A.jsonl B.jsonl
Exit code 1 if the minimum cosine is below --min-cos or any ids differ.
"""

import argparse
import json
import math
import sys


def load(path: str, key: str) -> list:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r[key] for r in sorted(rows, key=lambda r: r["i"])]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--ids", action="store_true")
    ap.add_argument("--min-cos", type=float, default=0.999)
    a = ap.parse_args()
    if a.ids:
        x, y = load(a.a, "ids"), load(a.b, "ids")
        bad = [i for i, (p, q) in enumerate(zip(x, y, strict=True)) if p != q]
        print(json.dumps({"texts": len(x), "different": bad}))
        return 1 if bad or len(x) != len(y) else 0
    x, y = load(a.a, "embedding"), load(a.b, "embedding")
    cos = [cosine(p, q) for p, q in zip(x, y, strict=True)]
    worst = min(range(len(cos)), key=cos.__getitem__)
    print(json.dumps({"texts": len(cos), "min_cos": min(cos), "mean_cos": sum(cos) / len(cos), "worst_text": worst}))
    return 1 if min(cos) < a.min_cos else 0


if __name__ == "__main__":
    sys.exit(main())
