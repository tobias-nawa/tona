#!/usr/bin/env python3 -I
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""How far does meaning search get on the recall bench? Embeds the archived sections and the requests of
recall_bench.py with tona-embed (Qwen3-Embedding, CPU) and ranks by cosine. Offline measurement for the decision on
an embedding model (#1637); nothing here is part of the product.

Per kind: hit@3 of the dense ranking without any threshold, hit@3 above a threshold set so that 10 % of the requests
that need nothing old (none/general and none/new) recall something, and a reciprocal rank fusion (k = 60) of
the dense ranking and the word ranking (all word options on, no thresholds).

    recall_embed.py --probe PROBE --embed TONA_EMBED --model MODEL.gguf --out work/tmp/recall --sessions 6
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall_bench as rb

INSTRUCT = (
    "Instruct: Given a request in a coding agent session, retrieve the earlier part of the session it refers to\n"
    "Query: "
)
SECTION_CHARS = 2400  # about 600 tokens: enough for the fact, bounded for CPU time


def section_text(msgs, first, last):
    parts = []
    for m in msgs[first:last]:
        t = m["content"]
        for c in m["calls"]:
            t += " " + json.dumps(c["args"])
        parts.append(f"{m['role']}: {t[:700]}")
    return "\n".join(parts)[:SECTION_CHARS]


def embed(embed_bin, model, texts, tmp):
    src, dst = tmp / "texts.jsonl", tmp / "vecs.jsonl"
    src.write_text("".join(json.dumps(t) + "\n" for t in texts))
    r = subprocess.run(
        [embed_bin, str(model), "--in", str(src), "--out", str(dst), "--backend", "cpu"],
        check=True,
        capture_output=True,
        text=True,
    )
    print(r.stderr.strip().splitlines()[-1], flush=True)
    out = []
    for line in dst.read_text().splitlines():
        v = json.loads(line)["embedding"]
        norm = math.sqrt(sum(x * x for x in v))
        out.append([x / norm for x in v])
    return out


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def collect(a):
    sess = []
    for seed in range(a.sessions):
        msgs, facts = rb.build_session(seed, a.turns)
        qs = rb.build_queries(seed, facts)
        cases = a.out / f"e{seed}.json"
        cases.write_text(json.dumps({"messages": msgs, "queries": [{"id": q["id"], "text": q["text"]} for q in qs]}))
        words = [
            "--cover",
            "0",
            "--min-terms",
            "1",
            "--split-identifiers",
            "1",
            "--stem",
            "1",
            "--german",
            "1",
            "--cover-known",
            "1",
        ]
        res = rb.run_probe(a.probe, cases, a.out / f"e{seed}.words.json", words)
        secs = res["section_list"]
        sess.append(
            {
                "seed": seed,
                "qs": qs,
                "secs": secs,
                "texts": [section_text(msgs, s["first"], s["last"]) for s in secs],
                "words": {q["id"]: q for q in res["queries"]},
            }
        )
    return sess


def rank_words(session, qid):
    """Section indexes in the order of the word search (all options, no thresholds)."""
    keys = {(s["first"], s["last"]): i for i, s in enumerate(session["secs"])}
    return [keys[(h["first"], h["last"])] for h in session["words"][qid]["ranked"]]


def rrf(*lists, k=60):
    score = {}
    for lst in lists:
        for r, i in enumerate(lst):
            score[i] = score.get(i, 0.0) + 1.0 / (k + r + 1)
    return sorted(score, key=lambda i: -score[i]), score


def evaluate(sess, qvec, svec, offsets):
    rows = []
    for si, s in enumerate(sess):
        lo, hi = offsets[si]
        sv = svec[lo:hi]
        for qi, q in enumerate(s["qs"]):
            sims = [dot(v, qvec[s["qoff"] + qi]) for v in sv]
            order = sorted(range(len(sims)), key=lambda i: -sims[i])
            fused, _ = rrf(order[:30], rank_words(s, q["id"]))
            gold = (
                None
                if q["gold"] is None
                else next(i for i, sec in enumerate(s["secs"]) if sec["first"] <= q["gold"] < sec["last"])
            )
            rows.append(
                {
                    "kind": q["kind"],
                    "session": s["seed"],
                    "gold": gold,
                    "dense": order[:3],
                    "top": sims[order[0]],
                    "rrf": fused[:3],
                    "none": q["gold"] is None,
                }
            )
    return rows


def report(rows):
    none = sorted(r["top"] for r in rows if r["kind"] in ("none/general", "none/new"))
    thr = none[int(0.9 * len(none))]
    print(f"threshold on the best cosine: {thr:.3f} (10% of none/general and none/new recall something)")
    print(f"{'kind':<14}{'n':>5}  {'dense hit@3':>12}  {'dense+thr':>10}  {'rrf hit@3':>10}")
    for kind in rb.KINDS:
        rs = [r for r in rows if r["kind"] == kind]
        if kind.startswith("none"):
            fa = sum(r["top"] >= thr for r in rs) / len(rs)
            print(f"{kind:<14}{len(rs):>5}  false alarms above the threshold: {100 * fa:5.1f}%")
            continue
        d = sum(r["gold"] in r["dense"] for r in rs) / len(rs)
        dt = sum(r["gold"] in r["dense"] and r["top"] >= thr for r in rs) / len(rs)
        f = sum(r["gold"] in r["rrf"] for r in rs) / len(rs)
        print(f"{kind:<14}{len(rs):>5}  {100 * d:11.1f}%  {100 * dt:9.1f}%  {100 * f:9.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", required=True, type=Path)
    ap.add_argument("--embed", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sessions", type=int, default=6)
    ap.add_argument("--turns", type=int, default=40)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sess = collect(a)
    texts, offsets, qtexts, qoff = [], [], [], 0
    for s in sess:
        offsets.append((len(texts), len(texts) + len(s["texts"])))
        texts += s["texts"]
        s["qoff"] = qoff
        qtexts += [INSTRUCT + q["text"] for q in s["qs"]]
        qoff += len(s["qs"])
    print(f"{len(texts)} sections, {len(qtexts)} requests", flush=True)
    svec = embed(a.embed, a.model, texts, a.out)
    qvec = embed(a.embed, a.model, qtexts, a.out)
    report(evaluate(sess, qvec, svec, offsets))


if __name__ == "__main__":
    main()
