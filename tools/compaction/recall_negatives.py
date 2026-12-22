#!/usr/bin/env python3 -I
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""False alarms of the recall search on general and no-match requests, per language, at several covers (#1637).

Data: bench/quality/recall-negatives.json, {language: {"general": [...], "new": [...]}} (test data only). Each list is
split once into a choosing half and a first-run half by a fixed seed (written in split()). Every request runs against
the sessions of recall_langs.py (statements in German, French, Spanish, Italian, English and mixed text), so one
request gives one trial per session; trials of one request are not independent, so the report also lists how many
distinct requests fire in at least one session.

    recall_negatives.py --probe PROBE --out DIR --covers 0.5 0.55 0.59 0.6 0.65
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall_bench as rb
import recall_langs as rl

DATA = Path(__file__).resolve().parents[2] / "bench" / "quality" / "recall-negatives.json"
DATA_FILE = [DATA]  # replaced by --data
WORDS = ["--split-identifiers", "1", "--unicode", "1", "--shared-start", "1", "--unknown-weight", "0.4"]


def split(items, name):
    """(choosing half, first-run half) of a list, fixed by the seed "negatives-split"."""
    order = list(range(len(items)))
    random.Random(f"negatives-split-{name}").shuffle(order)
    half = len(items) // 2
    return [items[i] for i in sorted(order[:half])], [items[i] for i in sorted(order[half:])]


def requests():
    """[(id, language, class, half, text)]"""
    data = json.loads(DATA_FILE[0].read_text())
    out = []
    for lang, classes in sorted(data.items()):
        for kind, items in sorted(classes.items()):
            choose, first = split(items, f"{lang}-{kind}")
            for half, part in (("choose", choose), ("first", first)):
                out += [(f"{lang}/{kind}/{half}/{i}", lang, kind, half, t) for i, t in enumerate(part)]
    return out


def run(probe, out, cover, sessions, extra=()):
    reqs = requests()
    res = defaultdict(
        lambda: {"trials": 0, "fired": 0, "tokens": [], "distinct": set(), "n": set(), "per": defaultdict(int)}
    )
    for key, (msgs, _qs) in sessions.items():
        cases = out / f"{key}.neg.json"
        cases.write_text(json.dumps({"messages": msgs, "queries": [{"id": r[0], "text": r[4]} for r in reqs]}))
        got = rb.run_probe(probe, cases, out / f"{key}.neg.{cover}.json", [*WORDS, "--cover", str(cover), *extra])
        by_id = {q["id"]: q for q in got["queries"]}
        for rid, lang, kind, half, _t in reqs:
            cell = res[(lang, kind, half)]
            cell["trials"] += 1
            cell["n"].add(rid)
            cell["per"][rid] += 0
            if by_id[rid]["taken"]:
                cell["fired"] += 1
                cell["tokens"].append(by_id[rid]["tokens"])
                cell["distinct"].add(rid)
                cell["per"][rid] += 1
    return res


def bootstrap(per, trials_per_request, rounds=2000):
    """95% interval of the false alarm rate, resampling whole requests (their trials are not independent)."""
    r = random.Random("bootstrap")
    counts = list(per.values())
    rates = sorted(sum(r.choice(counts) for _ in counts) / (len(counts) * trials_per_request) for _ in range(rounds))
    return 100 * rates[int(0.025 * rounds)], 100 * rates[int(0.975 * rounds)]


def table(cover, res):
    lines = [
        f"### cover {cover}",
        "",
        "| Lang | Class | Half | fired / trials, rate [95% by request] | requests that fire | "
        "tokens per false alarm (mean, max) |",
        "|---|---|---|---|---|---|",
    ]
    for (lang, kind, half), c in sorted(res.items()):
        lo, hi = bootstrap(c["per"], c["trials"] // len(c["n"]))
        tok = c["tokens"]
        cost = f"{sum(tok) / len(tok):.0f} / {max(tok)}" if tok else "-"
        lines.append(
            f"| {lang} | {kind} | {half} | {c['fired']} / {c['trials']}, {100 * c['fired'] / c['trials']:.1f}% "
            f"[{lo:.1f}, {hi:.1f}] | "
            f"{len(c['distinct'])} of {len(c['n'])} | {cost} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--covers", nargs="+", default=["0.5", "0.55", "0.59", "0.6", "0.65"])
    ap.add_argument("--sessions", type=int, default=12)
    ap.add_argument("--extra", default="", help="more probe arguments, one string")
    ap.add_argument("--data", type=Path, default=DATA, help="request file, same format as recall-negatives.json")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    DATA_FILE[0] = a.data
    a.out.mkdir(parents=True, exist_ok=True)
    sessions = {k: v for k, v in rl.sessions(a.sessions).items() if k.startswith("l")}
    for cover in a.covers:
        text = table(cover, run(a.probe, a.out, cover, sessions, a.extra.split()))
        (a.out / f"negatives.{cover}{a.tag}.md").write_text(text)
        print(text, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
