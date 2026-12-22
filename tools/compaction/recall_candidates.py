#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Candidate quality of the two-stage recall design (#1637, #1643): the word search F and the token table of the
loaded model each rank the archived sections; the joined list (reciprocal rank fusion, k = 60) is what a small
decision model would see. Reports hit at 1, 3, 5 and 10 per class for F, the token table and both joined, and writes
the candidate files for the decision model: per request the text, up to 10 candidates in joined order, the index of
the right one (null when nothing fits), class, language and the split (tuning: fact set 1; unseen: everything else).
All sentences are test data only.

    recall_candidates.py --probe PROBE --out DIR --gguf MODEL.gguf [--mode max|mean] [--benches 1 2 langs]
numpy and the gguf package are needed (see recall_tokvec.py).
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall_arms as ra
import recall_bench as rb
import recall_embed as re_

KS = (1, 3, 5, 10)
CAND_CHARS = 1200


def word_orders(probe, work, key, msgs, qs):
    """Section list and, per request, the section indexes in the order of the word search F (no thresholds)."""
    cases = work / f"{key}.json"
    cases.write_text(json.dumps({"messages": msgs, "queries": [{"id": q["id"], "text": q["text"]} for q in qs]}))
    args = ["--cover", "0", "--min-terms", "1", *ra.WORDS_F[:4], "--shared-start", "1", "--unknown-weight", "0.4"]
    res = rb.run_probe(probe, cases, work / f"{key}.out.json", args)
    idx = {(s["first"], s["last"]): i for i, s in enumerate(res["section_list"])}
    orders = {q["id"]: [idx[(h["first"], h["last"])] for h in q["ranked"]] for q in res["queries"]}
    return res["section_list"], orders


def fuse(*lists, k=60):
    score = defaultdict(float)
    for lst in lists:
        for r, i in enumerate(lst):
            score[i] += 1.0 / (k + r + 1)
    return sorted(score, key=lambda i: (-score[i], i))


def hits(rows):
    """{class: {arm: {k: share}}} over the requests that have a right section."""
    by = defaultdict(list)
    for r in rows:
        if r["right"] is not None:
            by[r["kind"]].append(r)
    return {
        kind: {arm: {k: sum(r["right"] in r[arm][:k] for r in rs) / len(rs) for k in KS} for arm in ("F", "D", "J")}
        for kind, rs in by.items()
    }


def table(bench, rows):
    lines = [
        f"### {bench}",
        "",
        "| Class | n | F at 1/3/5/10 | token table at 1/3/5/10 | joined at 1/3/5/10 |",
        "|---|---|---|---|---|",
    ]
    counts = defaultdict(int)
    for r in rows:
        if r["right"] is not None:
            counts[r["kind"]] += 1
    for kind, h in sorted(hits(rows).items()):
        cells = " | ".join("/".join(f"{100 * h[a][k]:.0f}" for k in KS) for a in ("F", "D", "J"))
        lines.append(f"| {kind} | {counts[kind]} | {cells} |")
    return "\n".join(lines) + "\n"


def collect(a, arm, bench):
    rows, files = [], []
    for key, msgs, qs in ra.sessions(bench, a.sessions):
        secs, f_orders = word_orders(a.probe, a.out, key, msgs, qs)
        texts = [re_.section_text(msgs, s["first"], s["last"]) for s in secs]
        sims = arm.similarities(texts, [q["text"] for q in qs])
        for q, row in zip(qs, sims, strict=True):
            d_order = sorted(range(len(row)), key=lambda i: -row[i])[:30]
            f_order = f_orders[q["id"]]
            joined = fuse(f_order[:30], d_order)
            right = ra.gold_index(secs, q["gold"])
            rows.append({"kind": q["kind"], "right": right, "F": f_order, "D": d_order, "J": joined})
            files.append(
                {
                    "request": q["text"],
                    "candidates": [texts[i][:CAND_CHARS] for i in joined[:10]],
                    "right": joined[:10].index(right) if right in joined[:10] else None,
                    "right_in_top10": right in joined[:10],
                    "class": q["kind"],
                    "bench": bench,
                    "split": "tuning" if bench == "1" else "unseen",
                }
            )
    return rows, files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--mode", default="max")
    ap.add_argument("--benches", nargs="+", default=["1", "2", "langs"])
    ap.add_argument("--sessions", type=int, default=12)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    arm = ra.make_arm(f"tokvec:{a.gguf}:{a.mode}")
    report = []
    for bench in a.benches:
        rows, files = collect(a, arm, bench)
        report.append(table(bench, rows))
        (a.out / f"candidates-{bench}.jsonl").write_text("".join(json.dumps(f) + "\n" for f in files))
        (a.out / f"rows-{bench}.json").write_text(json.dumps(rows))
    (a.out / "candidates.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
