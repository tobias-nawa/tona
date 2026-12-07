#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Aggregate run_yardstick.py output: per run mean and spread over rounds (round 0 is the warm-up and dropped)."""

import json
import statistics
import sys
from collections import defaultdict


def load(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]  # noqa: SIM115
    return [r for r in rows if r["round"] > 0]


def spread(vals):
    return (statistics.mean(vals), min(vals), max(vals)) if vals else (float("nan"),) * 3


def totals(rows):
    rounds = sorted({r["round"] for r in rows})
    acc = [sum(r["ok"] for r in rows if r["round"] == k) for k in rounds]
    tot = defaultdict(list)
    for k in rounds:
        sel = [r for r in rows if r["round"] == k]
        tot["enc"].append(sum(r["encode_ms"] or 0 for r in sel))
        tot["dec"].append(sum(r["image_decode_ms"] or 0 for r in sel))
        tot["tok"].append(sum(r["image_tokens"] for r in sel))
    print(f"correct per round {acc} of {len(rows) // len(rounds)}")
    for k, unit in (("enc", "ms"), ("dec", "ms"), ("tok", "tokens")):
        m, lo, hi = spread(tot[k])
        print(f"- sum over the set, {k}: mean {m:.0f} {unit} (min {lo:.0f}, max {hi:.0f})")


def table(rows):
    print("| image | image tokens | encoder ms (mean, min-max) | image prefill ms (mean, min-max) | correct |")
    print("|---|---|---|---|---|")
    ids = list(dict.fromkeys(r["id"] for r in rows))
    for i in ids:
        sel = [r for r in rows if r["id"] == i]
        e = spread([r["encode_ms"] for r in sel if r["encode_ms"] is not None])
        d = spread([r["image_decode_ms"] for r in sel if r["image_decode_ms"] is not None])
        ok = sum(r["ok"] for r in sel)
        print(
            f"| {i} | {sel[0]['image_tokens']} | {e[0]:.0f} ({e[1]:.0f}-{e[2]:.0f}) | "
            f"{d[0]:.0f} ({d[1]:.0f}-{d[2]:.0f}) | {ok}/{len(sel)} |"
        )


def main(paths):
    for p in paths:
        rows = load(p)
        print(f"## {p}")
        totals(rows)
        table(rows)


if __name__ == "__main__":
    main(sys.argv[1:])
