#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Run retrieval arms over the query set and write rankings, metrics and timings.

    python3 bench/retrieval/evaluate.py --rev origin/main --queries work/retrieval/queries.jsonl \\
        --arms grep,grep-rare,bm25 --split dev --out work/retrieval/run-lexical

Writes <out>.rankings.jsonl (one line per arm and query: the top 20 files) and <out>.summary.json (per arm and class:
hit@5, hit@10, MRR@10, nDCG@10, the query time, the build time, and the paired difference to --baseline with its
95 % interval and discordant counts). Dense arms live in dense_arms.py and register in ARMS when it can be imported.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import rcorpus
import rlexical
import rmetrics

TOP = 20
ERRORS: dict[str, str] = {}


def lexical_arms(texts: dict[str, str], target: int, overlap: int, wanted: list[str]) -> dict[str, dict]:
    """name -> {"build": seconds, "search": callable(query) -> ranked file list}."""
    arms: dict[str, dict] = {}
    if any(a.startswith("grep") for a in wanted):
        start = time.perf_counter()
        grep = rlexical.Grep(texts)
        build = time.perf_counter() - start
        arms["grep"] = {"build": build, "search": grep.rank_files}
        arms["grep-rare"] = {"build": build, "search": lambda q: grep.rank_files(q, rare=3)}
    if "bm25" in wanted:
        start = time.perf_counter()
        chunks, owners = rcorpus.chunk_corpus(texts, target, overlap)
        bm25 = rlexical.Bm25(chunks, owners)
        arms["bm25"] = {"build": time.perf_counter() - start, "search": bm25.rank_files, "chunks": len(chunks)}
    fts = [a for a in wanted if a.startswith("fts5-")]
    if fts:
        arms.update(fts5_arms(texts, target, overlap, fts))
    return arms


def fts5_arms(texts: dict[str, str], target: int, overlap: int, wanted: list[str]) -> dict[str, dict]:
    """fts5-trigram (OR of phrases), fts5-trigram-and (AND), fts5-unicode61 (porter, OR); one index per tokenizer."""
    chunks, owners = rcorpus.chunk_corpus(texts, target, overlap)
    kinds = {
        "fts5-trigram": ("trigram", "or"),
        "fts5-trigram-and": ("trigram", "and"),
        "fts5-unicode61": ("porter unicode61 remove_diacritics 2", "or"),
    }
    built: dict[str, tuple[rlexical.Fts5, float]] = {}
    arms: dict[str, dict] = {}
    for name in wanted:
        tokenizer, mode = kinds[name]
        if tokenizer not in built:
            start = time.perf_counter()
            index = rlexical.Fts5(str(rcorpus.ROOT / f"work/retrieval/fts5-{len(built)}.db"), chunks, owners, tokenizer)
            built[tokenizer] = (index, time.perf_counter() - start)
        index, seconds = built[tokenizer]
        arms[name] = {
            "build": seconds,
            "search": lambda q, i=index, m=mode: i.rank_files(q, m),
            "chunks": len(chunks),
            "bytes": index.size,
        }
    return arms


def load_arms(texts: dict[str, str], args: argparse.Namespace) -> dict[str, dict]:
    wanted = args.arms.split(",")
    arms = lexical_arms(texts, args.chunk_tokens, args.overlap, wanted)
    dense = [a for a in wanted if a not in arms]
    if dense:
        import dense_arms  # needs the venv of README.md; imported only when a dense arm is asked for

        for name in dense:  # one arm failing (a model that needs another library version) does not end the run
            try:
                arms.update(dense_arms.build_arms(texts, [name], args.chunk_tokens, args.overlap))
            except Exception as error:
                print(f"{name}: FAILED to build: {type(error).__name__}: {error}", file=sys.stderr)
                ERRORS[name] = f"{type(error).__name__}: {error}"[:300]
    return {a: arms[a] for a in wanted if a in arms}


def run_arm(search: Callable[[str], list[str]], queries: list[dict]) -> tuple[list[list[str]], list[float]]:
    rankings, seconds = [], []
    for q in queries:
        start = time.perf_counter()
        rankings.append(search(q["query"])[:TOP])
        seconds.append(time.perf_counter() - start)
    return rankings, seconds


METRICS = ("hit5", "hit10", "mrr10", "ndcg10")


def class_row(per: list[dict], seconds: list[float], idx: list[int]) -> dict:
    ms = [seconds[i] * 1000 for i in idx]
    row = {m: round(rmetrics.mean([per[i][m] for i in idx]), 4) for m in METRICS}
    row.update(
        n=len(idx), p50_ms=round(rmetrics.percentile(ms, 0.5), 2), p95_ms=round(rmetrics.percentile(ms, 0.95), 2)
    )
    return row


def paired(base: list[dict], mine: list[dict], idx: list[int]) -> dict:
    """Paired difference of hit@10 (mine minus base) over the queries `idx`, with a 95 % bootstrap interval."""
    a, b = [base[i]["hit10"] for i in idx], [mine[i]["hit10"] for i in idx]
    diff, lo, hi = rmetrics.paired_bootstrap(a, b)
    only_base, only_arm = rmetrics.discordant(a, b)
    return {"diff": round(diff, 4), "ci95": [round(lo, 4), round(hi, 4)], "only_base": only_base, "only_arm": only_arm}


def summarize(queries: list[dict], results: dict[str, dict], baseline: str) -> dict:
    """Per arm and class: mean metrics and time; per class the paired difference to the baseline arm."""
    per = {
        arm: [rmetrics.per_query(r, set(q["answers"])) for r, q in zip(res["rankings"], queries, strict=True)]
        for arm, res in results.items()
    }
    kinds = sorted({q["kind"] for q in queries})
    summary: dict = {}
    for arm, res in results.items():
        classes = {}
        for kind in kinds:
            idx = [i for i, q in enumerate(queries) if q["kind"] == kind]
            classes[kind] = class_row(per[arm], res["seconds"], idx)
            if baseline in per and arm != baseline:
                classes[kind]["hit10_vs_" + baseline] = paired(per[baseline], per[arm], idx)
        summary[arm] = {"build_s": round(res["build"], 2), "classes": classes}
        summary[arm].update({k: res[k] for k in ("chunks", "bytes") if k in res})
    return summary


def select_queries(args: argparse.Namespace, texts: dict[str, str]) -> list[dict]:
    queries = [json.loads(line) for line in args.queries.read_text().splitlines()]
    if args.max_files:
        queries = [q for q in queries if set(q["answers"]) & set(texts)]
    queries = [q for q in queries if args.split == "all" or q["split"] == args.split]
    if args.limit:
        seen: dict[str, int] = defaultdict(int)
        kept = []
        for q in queries:
            seen[q["kind"]] += 1
            if seen[q["kind"]] <= args.limit:
                kept.append(q)
        queries = kept
    return queries


def write_outputs(out: Path, header: dict, summary: dict, queries: list[dict], results: dict[str, dict]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".summary.json").write_text(json.dumps({"run": header, "arms": summary}, indent=1) + "\n")
    with out.with_suffix(".rankings.jsonl").open("w") as fh:
        for name, res in results.items():
            for q, ranking in zip(queries, res["rankings"], strict=True):
                fh.write(json.dumps({"arm": name, "id": q["id"], "files": ranking}) + "\n")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rev", default="origin/main")
    ap.add_argument("--queries", type=Path, default=rcorpus.ROOT / "work/retrieval/queries.jsonl")
    ap.add_argument("--arms", default="grep,grep-rare,bm25")
    ap.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    ap.add_argument("--chunk-tokens", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=32)
    ap.add_argument("--baseline", default="bm25")
    ap.add_argument("--limit", type=int, default=0, help="first N queries per class (smoke test)")
    ap.add_argument("--max-files", type=int, default=0, help="first N files in path order (smoke test of an arm)")
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    commit = rcorpus.resolve(args.rev)
    texts = rcorpus.load_corpus(commit)
    if args.max_files:
        texts = dict(sorted(texts.items())[: args.max_files])
    queries = select_queries(args, texts)
    results: dict[str, dict] = {}
    for name, arm in load_arms(texts, args).items():
        rankings, seconds = run_arm(arm["search"], queries)
        extra = {k: arm[k] for k in ("chunks", "bytes") if k in arm}
        results[name] = {"rankings": rankings, "seconds": seconds, "build": arm["build"], **extra}
        print(f"{name}: {len(queries)} queries, build {arm['build']:.1f} s", file=sys.stderr)
    header = {
        "commit": commit,
        "files": len(texts),
        "queries": len(queries),
        "split": args.split,
        "chunk_tokens": args.chunk_tokens,
        "overlap": args.overlap,
    }
    summary = summarize(queries, results, args.baseline)
    if ERRORS:
        summary["_errors"] = ERRORS
    write_outputs(args.out, header, summary, queries, results)
    print(json.dumps({"run": header, "arms": summary}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
