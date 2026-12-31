#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Arms B, C and D of the recall bench (#1637) on the same sessions as the word search.

    dense:  C (static word vectors), D (token table of a GGUF) and the Qwen3 reference rank the archived sections by
            cosine. One threshold on the best cosine is chosen on the first bench (10% of none/general and none/new
            requests recall something) and applied unchanged to the others.
    dict:   B (dictionary alternatives) runs the probe with the word options F plus per-request alternatives.

Usage:
    recall_arms.py dense --probe PROBE --out DIR --benches 1 2 langs --arm static:TABLE_DIR[:mode]
                         --arm tokvec:GGUF[:mode] --arm qwen:MODEL.gguf
    recall_arms.py dict  --probe PROBE --out DIR --dicts DICTDIR --benches 1 2 langs
numpy is needed by the embedders (use the venv python of the repo). Test data only.
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall_bench as rb
import recall_embed as re_
import recall_facts as rf
import recall_langs as rl

WORDS_F = [
    "--split-identifiers",
    "1",
    "--unicode",
    "1",
    "--shared-start",
    "1",
    "--unknown-weight",
    "0.4",
    "--cover",
    "0.5",
]
BUILD = Path(os.environ.get("TONA_BUILD_DIR", "work/build/cpu"))  # holds tona-tokenize and tona-embed


def sessions(bench, n):
    """[(key, messages, queries)] for fact set 1, fact set 2 or the language sets."""
    if bench == "langs":
        return [(k, *v[:2]) for k, v in rl.sessions(n).items()]
    rf.select(bench)
    out = []
    for seed in range(n):
        msgs, facts = rb.build_session(seed, 40)
        out.append((f"{bench}-{seed}", msgs, rb.build_queries(seed, facts)))
    return out


def sections_of(probe, work, key, msgs, qs):
    cases = work / f"{key}.json"
    cases.write_text(json.dumps({"messages": msgs, "queries": [{"id": q["id"], "text": q["text"]} for q in qs]}))
    res = rb.run_probe(probe, cases, work / f"{key}.out.json", ["--cover", "0", "--min-terms", "1", *WORDS_F[:6]])
    return res["section_list"]


def gold_index(secs, gold):
    return None if gold is None else next(i for i, s in enumerate(secs) if s["first"] <= gold < s["last"])


class Qwen:
    def __init__(self, model, embed_bin):
        self.name, self.model, self.bin = "qwen3-embedding-0.6b", model, embed_bin

    def similarities(self, sections, queries):
        tmp = Path("work/tmp/recall-arms-qwen")
        tmp.mkdir(parents=True, exist_ok=True)
        sv = re_.embed(self.bin, self.model, sections, tmp)
        qv = re_.embed(self.bin, self.model, [re_.INSTRUCT + q for q in queries], tmp)
        return [[re_.dot(q, s) for s in sv] for q in qv]


def make_arm(spec):
    kind, _, rest = spec.partition(":")
    path, _, mode = rest.partition(":")
    if kind == "static":
        import recall_static

        return recall_static.StaticEmbedder(path, mode=mode or "mean")
    if kind == "tokvec":
        import recall_tokvec

        return recall_tokvec.TokenTableEmbedder(
            path, str(BUILD / "tona-tokenize"), mode=mode or "mean", cache_dir="work/tmp/recall-tokvec"
        )
    return Qwen(path, BUILD / "tona-embed")


def score(arm, probe, work, bench, n):
    """Rows per request: kind, gold section, the three best sections, the best cosine, seconds per request."""
    rows = []
    for key, msgs, qs in sessions(bench, n):
        secs = sections_of(probe, work, key, msgs, qs)
        texts = [re_.section_text(msgs, s["first"], s["last"]) for s in secs]
        t0 = time.time()
        sims = arm.similarities(texts, [q["text"] for q in qs])
        dt = (time.time() - t0) / max(len(qs), 1)
        for q, row in zip(qs, sims, strict=True):
            order = sorted(range(len(row)), key=lambda i: -row[i])
            mean = sum(row) / len(row)
            std = (sum((x - mean) ** 2 for x in row) / len(row)) ** 0.5 or 1.0
            rows.append(
                {
                    "kind": q["kind"],
                    "gold": gold_index(secs, q["gold"]),
                    "top3": order[:3],
                    "best": float(row[order[0]]),
                    "z": (row[order[0]] - mean) / std,
                    "sec": dt,
                }
            )
    return rows


def threshold(rows, field="best"):
    none = sorted(r[field] for r in rows if r["kind"].startswith("none/general") or r["kind"].startswith("none/new"))
    return none[int(0.9 * len(none))]


def report(name, bench, rows, thr, field="best"):
    by = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    lines = [
        f"### {name} on {bench}, threshold {thr:.3f}",
        "",
        "| Class | n | hit at 3 | hit above threshold / false alarms |",
        "|---|---|---|---|",
    ]
    for kind in sorted(by):
        rs = by[kind]
        if kind.startswith("none"):
            lines.append(f"| {kind} | {len(rs)} | - | {100 * sum(r[field] >= thr for r in rs) / len(rs):.0f}% |")
        else:
            d = sum(r["gold"] in r["top3"] for r in rs) / len(rs)
            dt = sum(r["gold"] in r["top3"] and r[field] >= thr for r in rs) / len(rs)
            lines.append(f"| {kind} | {len(rs)} | {100 * d:.0f}% | {100 * dt:.0f}% |")
    lines.append(f"\nSeconds per request: {sum(r['sec'] for r in rows) / len(rows):.4f}\n")
    return "\n".join(lines)


def dense(a):
    for spec in a.arm:
        arm = make_arm(spec)
        thr = None
        out = []
        for bench in a.benches:
            rows = score(arm, a.probe, a.out, bench, a.sessions)
            thr = threshold(rows, a.field) if thr is None else thr
            out.append(report(arm.name, bench, rows, thr, a.field))
        label = spec.rsplit("/", 1)[-1].replace(":", "_") + ("_z" if a.field == "z" else "")
        (a.out / f"{label}.md").write_text("\n".join(out))
        print("\n".join(out), flush=True)


def dict_arm(a):
    import recall_dict

    tables = recall_dict.load_tables(a.dicts)
    for bench in a.benches:
        rows = []
        for key, msgs, qs in sessions(bench, a.sessions):
            case = {"messages": msgs, "queries": [{"id": q["id"], "text": q["text"]} for q in qs]}
            case = recall_dict.add_alts(case, tables)
            (a.out / f"{key}.B.json").write_text(json.dumps(case))
            res = rb.run_probe(a.probe, a.out / f"{key}.B.json", a.out / f"{key}.B.out.json", WORDS_F)
            got = {q["id"]: q for q in res["queries"]}
            for q in qs:
                taken = got[q["id"]]["taken"]
                row = {"kind": q["kind"], "tokens": got[q["id"]]["tokens"], "fired": bool(taken)}
                if q["gold"] is not None:
                    row["hit3"] = any(rb.covers(s, q["gold"]) for s in taken)
                rows.append(row)
        print(f"### B (dictionaries) on {bench}\n")
        print("\n".join(rl.table(rows)) + "\n", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("dense", "dict"))
    ap.add_argument("--probe", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--benches", nargs="+", default=["1", "2", "langs"])
    ap.add_argument("--sessions", type=int, default=12)
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--dicts", type=Path)
    ap.add_argument(
        "--field",
        choices=("best", "z"),
        default="best",
        help="score the threshold applies to; z is the best cosine in standard deviations above the request mean",
    )
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    (dense if a.mode == "dense" else dict_arm)(a)


if __name__ == "__main__":
    main()
