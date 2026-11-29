#!/usr/bin/env python3
"""Fit the ranking weights of Lookback on labelled candidates, with a held-out split, and report the ablation.

Input: the candidate lines that `tona-compact-replay --dump-features FILE` writes at every compaction, one set per
session, with the session's messages (and for synthetic sessions its labels). A candidate (a section at one
compaction) is a positive when a later step needs it:

  labelled sessions: it holds a keep fact, the first mention of a returns fact or the new side of a superseded fact;
                     it is a negative otherwise (hard ones hold fade facts or the old side of a superseded fact)
  proxy (--proxy): an assistant message within the next 400 messages names an anchor of the section (path, symbol)

The model is a logistic regression over [relevance, age, trending, importance, stale, refetch, open, rating] with L2
(8 weights, no more). Stale and refetch enter the score with a minus; the printed weights are for `--weights` of the
replay tool and TONA_LOOKBACK_WEIGHTS, scaled so that the absolute values sum to 1. Sessions are split by index: every
third one is held out. Reported: held-out AUC and precision of the top third, then the AUC with each feature left out.

Usage: fit_weights.py --set MESSAGES.json FEATURES.jsonl [LABELS.json] [--set ...] [--proxy] [--epochs N]
"""

import argparse
import json
import math
import re

FEATURES = ("relevance", "age", "trending", "importance", "stale", "refetch", "open", "rating")
SYMBOL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:_[A-Za-z0-9]+)[A-Za-z0-9_]*|[\w./-]+\.[a-z]{1,5}")


def anchors(text):
    return {a for a in SYMBOL_RE.findall(text) if len(a) >= 6}


def text_of(m):
    return m["content"] + " " + " ".join(json.dumps(c["args"]) for c in m.get("calls", []))


def label_with_facts(row, labels):
    """1 if the section holds something a later step needs; sections with only fade facts or the old side of a
    superseded fact are negatives (the hard ones)."""
    lo, hi = row["first"], row["last"]
    for f in labels["facts"]:
        if f["class"] in ("keep", "returns") and lo <= f["msg"] < hi:
            return 1
        if f["class"] == "superseded" and "msg_new" in f and lo <= f["msg_new"] < hi:
            return 1
    return 0


def label_with_proxy(row, msgs, horizon=400):
    own = anchors(" ".join(text_of(m) for m in msgs[row["first"] : row["last"]]))
    later = " ".join(text_of(m) for m in msgs[row["end"] : row["end"] + horizon] if m["role"] == "assistant")
    return 1 if any(a in later for a in own) else 0


def load(spec, proxy):
    msgs_path, feat_path, *rest = spec
    with open(msgs_path, encoding="utf-8") as fh:
        msgs = json.load(fh)
    labels = None
    if rest:
        with open(rest[0], encoding="utf-8") as fh:
            labels = json.load(fh)
    rows = []
    with open(feat_path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            y = label_with_proxy(r, msgs) if proxy or not labels else label_with_facts(r, labels)
            rows.append(([float(r[k]) for k in FEATURES], y))
    return rows


def fit(rows, cols, epochs=400, lr=0.5, l2=0.01):
    w, b = [0.0] * len(cols), 0.0
    for _ in range(epochs):
        gw, gb = [0.0] * len(cols), 0.0
        for x, y in rows:
            z = b + sum(w[i] * x[c] for i, c in enumerate(cols))
            err = 1 / (1 + math.exp(-max(-30, min(30, z)))) - y
            for i, c in enumerate(cols):
                gw[i] += err * x[c]
            gb += err
        n = max(1, len(rows))
        w = [wi - lr * (g / n + l2 * wi) for wi, g in zip(w, gw, strict=True)]
        b -= lr * gb / n
    return w, b


def auc(rows, score):
    pos = [score(x) for x, y in rows if y]
    neg = [score(x) for x, y in rows if not y]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def precision_top(rows, score):
    k = max(1, len(rows) // 3)
    top = sorted(rows, key=lambda r: -score(r[0]))[:k]
    return sum(y for _, y in top) / k


def report(train, held, epochs):
    cols = list(range(len(FEATURES)))
    w, _ = fit(train, cols, epochs)
    total = sum(abs(v) for v in w) or 1
    print("fitted weights (replay --weights order):", ",".join(f"{abs(v) / total:.3f}" for v in w))
    print("coefficient signs (stale and refetch should be negative):", [1 if v >= 0 else -1 for v in w])
    print(f"train {len(train)} rows, held-out {len(held)} rows")
    score = linear(w, cols)
    print(f"held-out AUC {auc(held, score):.3f}, precision of the top third {precision_top(held, score):.3f}")
    for drop in cols:
        keep = [c for c in cols if c != drop]
        wd, _ = fit(train, keep, epochs)
        print(f"without {FEATURES[drop]:10s} held-out AUC {auc(held, linear(wd, keep)):.3f}")


def linear(w, cols):
    return lambda x: sum(w[i] * x[c] for i, c in enumerate(cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="+", action="append", required=True, metavar="FILE")
    ap.add_argument("--proxy", action="store_true")
    ap.add_argument("--epochs", type=int, default=400)
    a = ap.parse_args()
    sets = [load(s, a.proxy) for s in a.set]
    train = [r for i, s in enumerate(sets) if i % 3 != 2 for r in s]
    held = [r for i, s in enumerate(sets) if i % 3 == 2 for r in s] or train
    report(train, held, a.epochs)


if __name__ == "__main__":
    main()
