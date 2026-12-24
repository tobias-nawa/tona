#!/usr/bin/env python3 -I
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Upper bound for a decision stage without training (#1637, #1643): the loaded model answers "does this earlier part
fit the request" through option probabilities (tona-option-probs) over the candidates of recall_candidates.py.

    recall_judge.py prep --cands DIR --out FILE.tsv [--per-class 12] [--top 5]
        One row per (request, candidate): id, request, candidate. Requests are a fixed sample per class so that a run
        has a known size. Writes FILE.tsv.meta.json with the labels (right candidate or none, class, bench, split).
    recall_judge.py score --meta FILE.tsv.meta.json --probs OUT.probs [--max-false-alarm 0.10]
        The threshold on p(Yes) is the lowest one at which the tuning requests that need nothing (none/general and
        none/new) get at most the given share of false alarms; it is applied unchanged to the unseen requests. Per
        class: share of requests where the best candidate is the right one and passes the threshold, and for the none
        classes the share that fire.
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


def esc(text):
    return text.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n")


def load_requests(cands):
    out = []
    for f in sorted(Path(cands).glob("candidates-*.jsonl")):
        out += [json.loads(line) for line in f.read_text().splitlines() if line]
    return out


def prep(a):
    r = random.Random("judge")
    by = defaultdict(list)
    for i, q in enumerate(load_requests(a.cands)):
        by[(q["bench"], q["class"])].append((i, q))
    rows, meta = [], {}
    for key in sorted(by):
        for i, q in r.sample(by[key], min(a.per_class, len(by[key]))):
            meta[i] = {"class": q["class"], "bench": q["bench"], "split": q["split"], "right": q["right"]}
            top = q["candidates"][: a.top]
            for rank, cand in enumerate(top):
                rows.append(f"{i}-{rank}\t{esc(q['request'])}\t{esc(cand)}\n")
    Path(a.out).write_text("".join(rows))
    Path(str(a.out) + ".meta.json").write_text(json.dumps({"top": a.top, "requests": meta}))
    print(f"{len(meta)} requests, {len(rows)} judgments")


def read_probs(path):
    p = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("#") or not line:
            continue
        f = line.split("\t")
        p[f[0]] = float(f[3]) / max(float(f[3]) + float(f[4]), 1e-9)  # p(Yes) among Yes and No
    return p


def best_per_request(meta, probs):
    out = {}
    for i in meta["requests"]:
        scores = [probs.get(f"{i}-{k}") for k in range(meta["top"])]
        scores = [(s, k) for k, s in enumerate(scores) if s is not None]
        if scores:
            out[i] = max(scores)
    return out


def none_class(kind):
    return kind.startswith("none")


def pick_threshold(meta, best, limit):
    tuning = sorted(
        s
        for i, (s, _) in best.items()
        if meta["requests"][i]["split"] == "tuning" and meta["requests"][i]["class"] in ("none/general", "none/new")
    )
    if not tuning:
        return 0.5
    cut = tuning[min(len(tuning) - 1, int((1 - limit) * len(tuning)))]
    return min(1.0, cut + 1e-9)


def score(a):
    meta = json.loads(Path(a.meta).read_text())
    best = best_per_request(meta, read_probs(a.probs))
    thr = pick_threshold(meta, best, a.max_false_alarm)
    print(f"threshold on p(Yes): {thr:.3f} (from the tuning none/general and none/new requests)\n")
    by = defaultdict(list)
    for i, (s, k) in best.items():
        m = meta["requests"][i]
        by[(m["bench"], m["class"])].append((s >= thr, m["right"] is not None and k == m["right"]))
    print("| Bench | Class | n | right and above threshold / false alarms | right as best |")
    print("|---|---|---|---|---|")
    for (bench, kind), rs in sorted(by.items()):
        fired = sum(f for f, _ in rs) / len(rs)
        right = sum(f and ok for f, ok in rs) / len(rs)
        best_ok = sum(ok for _, ok in rs) / len(rs)
        shown = fired if none_class(kind) else right
        as_best = "-" if none_class(kind) else f"{100 * best_ok:.0f}%"
        print(f"| {bench} | {kind} | {len(rs)} | {100 * shown:.0f}% | {as_best} |")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--cands", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-class", type=int, default=12)
    p.add_argument("--top", type=int, default=5)
    s = sub.add_parser("score")
    s.add_argument("--meta", required=True)
    s.add_argument("--probs", required=True)
    s.add_argument("--max-false-alarm", type=float, default=0.10)
    a = ap.parse_args(argv)
    (prep if a.cmd == "prep" else score)(a)


if __name__ == "__main__":
    sys.exit(main())
