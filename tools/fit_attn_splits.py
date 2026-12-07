#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Fits the split-count model of the CUDA decode attention (engine/backends/cuda/split_pick.h, AttnModel) on one GPU's
sweep and judges it on another's. Input: CSV files of `tona-attn-sweep` (one per GPU).

Usage: tools/fit_attn_splits.py FIT.csv [CHECK.csv ...]   (seeded random search, the same numbers on every run)
Prints the coefficients and, per file, the mean and worst time of the model's count over the best count of the sweep
(1.00 = always the best), the same over the layouts the engine runs, and for fixed counts. Standard library only.
"""

import math
import random
import sys

KINDS = ("dense256", "dense128")
COEFFICIENTS = ("fixed_us", "token_us", "bandwidth_eff", "combine_us", "occupancy")


def load(path: str):
    """Returns (sms, bandwidth in GB/s, rows (kind, n_head, n_kv, head_dim, ctx, nb, splits, us))."""
    sms, bandwidth, rows = 0, 0.0, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                fields = dict(item.split("=") for item in line.split()[2:])
                sms, bandwidth = int(fields["sms"]), float(fields["bandwidth_gbs"])
            elif not line.startswith("kind"):
                k, nh, nkv, hd, ctx, nb, s, ms = line.strip().split(",")
                rows.append((k, int(nh), int(nkv), int(hd), int(ctx), int(nb), int(s), float(ms) * 1000.0))
    return sms, bandwidth, rows


def predicted_us(p, sms: int, bandwidth: float, row) -> float:
    fixed, token, eff, combine, occ = p
    _, n_head, n_kv, hd, ctx, nb, splits, _ = row
    waves = math.ceil(splits * n_kv * nb / (sms * occ))
    serial = waves * ctx / splits * token * hd / 256
    floor = ctx * n_kv * hd * 4 * nb / (bandwidth * 1e3) / eff
    return fixed + max(serial, floor) + combine * splits * nb * n_head * hd / 256


def cases(rows):
    groups = {}
    for r in rows:
        if r[0] in KINDS:
            groups.setdefault((r[0], r[2], r[4], r[5]), []).append(r)
    return list(groups.values())


def cost(p, sms: int, bandwidth: float, rows) -> tuple[float, float]:
    """Mean and worst of time(model's count) / time(best count) over the cases of a sweep."""
    ratios = []
    for rs in cases(rows):
        best = min(r[7] for r in rs)
        pick = min(rs, key=lambda r: predicted_us(p, sms, bandwidth, r))
        ratios.append(pick[7] / best)
    return sum(ratios) / len(ratios), max(ratios)


POINTS = ((2048, 4), (16384, 1), (16384, 4))  # the points the engine's calibration sums over (attn_calib.cu)


def layout_cost(p, sms: int, bandwidth: float, rows) -> float:
    """Mean over the layouts (kind, KV heads) of the cost of the one count the engine would use: the count with the
    smallest time summed over POINTS, against the measured best of the same sum."""
    layouts = {}
    for r in rows:
        if r[0] in KINDS and (r[4], r[5]) in POINTS and r[6] >= 32:
            layouts.setdefault((r[0], r[2]), []).append(r)
    ratios = []
    for rs in layouts.values():
        counts = sorted({r[6] for r in rs})
        measured = {c: sum(r[7] for r in rs if r[6] == c) for c in counts}
        model = {c: sum(predicted_us(p, sms, bandwidth, r) for r in rs if r[6] == c) for c in counts}
        ratios.append(measured[min(model, key=model.get)] / min(measured.values()))
    return sum(ratios) / len(ratios)


def fixed_cost(count: int, rows) -> float:
    ratios = []
    for rs in cases(rows):
        by_count = {r[6]: r[7] for r in rs}
        ratios.append(by_count[count] / min(by_count.values()))
    return sum(ratios) / len(ratios)


def fit(sms: int, bandwidth: float, rows, tries: int = 6000):
    rng = random.Random(1)
    best = None
    for _ in range(tries):
        p = (
            10 ** rng.uniform(0, 1.3),
            10 ** rng.uniform(-1.5, 0),
            10 ** rng.uniform(-1, 0),
            10 ** rng.uniform(-3, -0.5),
            rng.choice((1, 2, 3, 4, 5, 6, 8, 10, 12, 16)),
        )
        score = cost(p, sms, bandwidth, rows)[0] + 3 * layout_cost(p, sms, bandwidth, rows)
        if best is None or score < best[0]:
            best = (score, p)
    return best[1]


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    sms, bandwidth, rows = load(sys.argv[1])
    p = fit(sms, bandwidth, rows)
    print("fit on", sys.argv[1], " ".join(f"{n}={v:.4g}" for n, v in zip(COEFFICIENTS, p, strict=True)))
    for path in sys.argv[1:]:
        s, b, r = load(path)
        mean, worst = cost(p, s, b, r)
        fixed = " ".join(f"fixed {c}: {fixed_cost(c, r):.3f}" for c in (32, 64, 128))
        layouts = layout_cost(p, s, b, r)
        print(f"{path}: {s} SMs, model mean {mean:.3f} worst {worst:.2f}, engine layouts {layouts:.3f}; {fixed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
