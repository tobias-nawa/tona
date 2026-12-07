#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The paraphrase query set: items for offline writers, the overlap filter, the assembled set.

    python3 bench/retrieval/paraphrase.py items  --rev <commit> --out work/retrieval/para      # sample, write batches
    # ... writers fill work/retrieval/para/out-NN.json (query id -> query text) ...
    # a second `items` call in the same directory draws PER_CLASS more items per class (files in-r2-NN, out-r2-NN)
    python3 bench/retrieval/paraphrase.py assemble --rev <commit> --raw work/retrieval/para --out bench/retrieval/data

The classes of make_queries.py quote their answer, which rewards lexical search by construction. Here a writer sees the
thing to find (a documentation section, a function with its comment, a function body) and describes it in own words
without its identifiers and rare terms. Classes: heading-para, symbol-doc-para, behaviour. The files sampled follow
from the seed and the commit; the texts are data in the repository, so the set is reproducible without the writers.

Filter (stated before the first run): a query is dropped when more than MAX_OVERLAP of its content terms are among the
TOP_TERMS terms of highest tf-idf of an answer file (terms as in rlexical.terms), when any of its terms is among the
TOP_STRICT highest, or when it contains the name of the symbol. The overlap of the original (quoting) queries is
reported next to it.
"""

import argparse
import ast
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

import make_queries as mq
import rcorpus
import rlexical

SEED = 73
PER_CLASS = 500
BATCHES = 10
TOP_TERMS = 30
TOP_STRICT = 10
MAX_OVERLAP = 0.15
CODE_EXT = (".py", ".go", *mq.CXX_EXT)
CONDITION = re.compile(r"\b(if|switch|while|for)\b")
HEADING_SKIP = ("research/measurements/", "research/papers")


def python_defs(path: str, text: str) -> list[dict]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    lines = text.splitlines()
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        doc = " ".join((ast.get_docstring(node) or "").split("\n\n")[0].split())
        first = node.body[0]
        has_doc = isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant)
        start = first.end_lineno if has_doc and doc else node.lineno - 1
        body = lines[start : node.end_lineno] if has_doc and doc else lines[node.lineno - 1 : node.end_lineno]
        head = [lines[node.lineno - 1]] if has_doc and doc else []
        out.append(
            {
                "name": node.name,
                "path": path,
                "doc": doc,
                "body": head + body,
                "function": not isinstance(node, ast.ClassDef),
            }
        )
    return out


def native_defs(path: str, text: str) -> list[dict]:
    lines = text.splitlines()
    out = []
    for i, line in enumerate(lines):
        if not line or line[0] in " \t/#}*":
            continue
        if path.endswith(".go"):
            m = mq.GO_DEF.match(line)
            name, function = ((m.group(1) or m.group(2)), bool(m.group(1))) if m else (None, False)
        else:
            fm = mq.CXX_DEF.match(line)
            m = fm or mq.CXX_TYPE.match(line)
            name, function = (m.group(1), fm is not None) if m else (None, False)
        if not name:
            continue
        end = next((j for j in range(i + 1, min(i + 80, len(lines))) if lines[j].startswith("}")), None)
        if end is None:
            continue
        out.append(
            {
                "name": name,
                "path": path,
                "doc": mq.comment_above(lines, i),
                "body": lines[i : end + 1],
                "function": function,
            }
        )
    return out


def definitions(texts: dict[str, str]) -> list[dict]:
    out: list[dict] = []
    for path in sorted(texts):
        if "third_party" in path:
            continue
        if path.endswith(".py"):
            out.extend(python_defs(path, texts[path]))
        elif path.endswith(CODE_EXT):
            out.extend(native_defs(path, texts[path]))
    return out


def headings(texts: dict[str, str]) -> dict[str, dict]:
    """heading text -> {"paths": files holding it, "body": the section text of the first file}."""
    found: dict[str, dict] = {}
    for path in sorted(texts):
        if not path.endswith(".md") or not path.startswith(("docs/", "research/")) or path.startswith(HEADING_SKIP):
            continue
        lines, in_code = texts[path].splitlines(), False
        for i, line in enumerate(lines):
            in_code ^= line.startswith("```")
            m = None if in_code else mq.HEADING.match(line)
            if not m or len(mq.clean_heading(m.group(2)).split()) < 3:
                continue
            level = len(m.group(1))
            body: list[str] = []
            for nxt in lines[i + 1 :]:
                n = mq.HEADING.match(nxt)
                if n and len(n.group(1)) <= level:
                    break
                body.append(nxt)
            entry = found.setdefault(mq.clean_heading(m.group(2)), {"paths": [], "body": "\n".join(body)[:1500]})
            entry["paths"].append(path)
    return found


def usable_defs(defs: list[dict]) -> list[dict]:
    owners: dict[str, set[str]] = {}
    for d in defs:
        owners.setdefault(d["name"], set()).add(d["path"])
    return [
        d
        for d in defs
        if len(d["name"]) >= 4
        and not d["name"].startswith("test_")
        and len(owners[d["name"]]) <= mq.MAX_SYMBOL_FILES
        and 3 <= len(d["body"]) <= 60
    ]


def is_behaviour(d: dict) -> bool:
    return d["function"] and len(d["body"]) >= 6 and CONDITION.search("\n".join(d["body"])) is not None


def candidates(texts: dict[str, str]) -> dict[str, list[dict]]:
    usable = usable_defs(definitions(texts))
    doc = [d for d in usable if len(d["doc"].split()) >= mq.MIN_WORDS]
    doc_names = {d["name"] for d in doc}
    behaviour = [d for d in usable if d["name"] not in doc_names and is_behaviour(d)]
    heads = {
        h: v for h, v in headings(texts).items() if len(v["paths"]) <= mq.MAX_SYMBOL_FILES and len(v["body"]) >= 300
    }
    return {
        "symbol-doc-para": doc,
        "behaviour": behaviour,
        "heading-para": [{"heading": h, **v} for h, v in heads.items()],
    }


def item(kind: str, c: dict, owners: dict[str, set[str]]) -> dict:
    if kind == "heading-para":
        return {
            "id": mq.qid(kind, c["heading"]),
            "kind": kind,
            "source": c["heading"],
            "answers": sorted(set(c["paths"])),
            "text": "Section title (a topic hint; do not reuse its words): " + c["heading"] + "\n\n" + c["body"],
        }
    text = ("Comment: " + c["doc"] + "\n" if kind == "symbol-doc-para" else "") + "\n".join(c["body"][:60])
    return {
        "id": mq.qid(kind, c["name"]),
        "kind": kind,
        "source": c["name"],
        "answers": sorted(owners[c["name"]]),
        "text": text,
    }


def sample_items(texts: dict[str, str], exclude: set[str], rnd: str) -> list[dict]:
    """PER_CLASS items per class by seed; `exclude` holds ids of earlier rounds (a later round draws from the rest)."""
    cands = candidates(texts)
    owners: dict[str, set[str]] = {}
    for d in definitions(texts):
        owners.setdefault(d["name"], set()).add(d["path"])
    items = []
    for kind in sorted(cands):
        pool = sorted(cands[kind], key=lambda c: mq.qid(kind, c.get("name") or c["heading"]))
        pool = [c for c in pool if mq.qid(kind, c.get("name") or c["heading"]) not in exclude]
        for c in random.Random(f"{SEED}{kind}{rnd}").sample(pool, min(PER_CLASS, len(pool))):
            items.append(item(kind, c, owners))
    return items


def cmd_items(args: argparse.Namespace) -> None:
    commit = rcorpus.resolve(args.rev)
    exclude = {i["id"] for f in sorted(args.out.glob("items*.json")) for i in json.loads(f.read_text())["items"]}
    tag = "" if not exclude else f"-r{args.round}"
    items = sample_items(rcorpus.load_corpus(commit), exclude, tag)
    args.out.mkdir(parents=True, exist_ok=True)
    random.Random(SEED).shuffle(items)  # every writer gets all three kinds
    for b in range(BATCHES):
        (args.out / f"in{tag}-{b:02d}.json").write_text(json.dumps(items[b::BATCHES], indent=1) + "\n")
    (args.out / f"items{tag}.json").write_text(json.dumps({"commit": commit, "items": items}, indent=1) + "\n")
    print(
        f"commit {commit}: {len(items)} items in {BATCHES} batches", Counter(i["kind"] for i in items), file=sys.stderr
    )


def distinctive(texts: dict[str, str]) -> dict[str, list[str]]:
    """path -> its terms by descending tf-idf (terms of three or more characters, no digits-only, no stop words)."""
    counts = {p: Counter(t for t in rlexical.terms(x) if len(t) >= 3 and not t.isdigit()) for p, x in texts.items()}
    df: Counter = Counter()
    for c in counts.values():
        df.update(c.keys())
    n = len(texts)
    return {
        p: [t for t, _ in sorted(c.items(), key=lambda kv: (-kv[1] * math.log(n / df[kv[0]]), kv[0]))[:TOP_TERMS]]
        for p, c in counts.items()
    }


def query_terms(query: str) -> list[str]:
    return [
        t for t in dict.fromkeys(rlexical.terms(query)) if len(t) >= 3 and not t.isdigit() and t not in rlexical.STOP
    ]


def overlap_of(query: str, answers: list[str], dist: dict[str, list[str]]) -> tuple[float, bool]:
    """(largest share of the query terms in the top TOP_TERMS of an answer, any term in its top TOP_STRICT)."""
    terms = query_terms(query)
    if not terms:
        return 1.0, True
    share, strict = 0.0, False
    for path in answers:
        top = set(dist.get(path, []))
        share = max(share, sum(t in top for t in terms) / len(terms))
        strict = strict or any(t in set(dist.get(path, [])[:TOP_STRICT]) for t in terms)
    return round(share, 3), strict


def quantiles(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))] if ordered else float("nan")  # noqa: E731
    return {
        "n": len(ordered),
        "p25": pick(0.25),
        "p50": pick(0.5),
        "p75": pick(0.75),
        "p90": pick(0.9),
        "max": pick(1.0),
    }


def drop_reason(it: dict, query: str, share: float, strict: bool) -> str:
    """Why the query is dropped, or an empty string: the symbol name in it, a top term of an answer, overlap."""
    if it["kind"] != "heading-para" and it["source"].lower() in query.lower():
        return "contains the symbol name"
    if strict:
        return "strict term"
    return "overlap" if share > MAX_OVERLAP else ""


def load_items_and_queries(raw_dir: Path, commit: str) -> tuple[list[dict], dict[str, str]]:
    items: list[dict] = []
    for f in sorted(raw_dir.glob("items*.json")):
        part = json.loads(f.read_text())
        assert part["commit"] == commit, "items were sampled at another commit"
        items.extend(part["items"])
    raw: dict[str, str] = {}
    for f in sorted(raw_dir.glob("out*.json")):
        raw.update(json.loads(f.read_text()))
    return items, raw


def filter_items(items: list[dict], raw: dict[str, str], dist: dict[str, list[str]]) -> dict:
    """Apply the filter: {"kept": queries, "dropped": Counter, "before": {kind: shares}, "after": {kind: shares}}."""
    out: dict = {"kept": [], "dropped": Counter(), "before": {}, "after": {}}
    seen_ids: set[str] = set()
    for it in items:
        kind = it["kind"]
        query = " ".join(str(raw.get(it["id"], "")).split())
        reason = "duplicate id" if it["id"] in seen_ids else "" if query else "missing"
        seen_ids.add(it["id"])  # one name defined twice gets one id and one query
        if not reason:
            share, strict = overlap_of(query, it["answers"], dist)
            out["before"].setdefault(kind, []).append(share)
            reason = drop_reason(it, query, share, strict)
        if reason:
            out["dropped"][kind, reason] += 1
            continue
        out["after"].setdefault(kind, []).append(share)
        out["kept"].append(
            {
                "id": it["id"],
                "kind": kind,
                "query": query,
                "answers": it["answers"],
                "source": it["source"],
                "overlap": share,
                "split": mq.split_of(it["id"]),
            }
        )
    out["kept"].sort(key=lambda q: (q["kind"], q["id"]))
    return out


def cmd_assemble(args: argparse.Namespace) -> None:
    commit = rcorpus.resolve(args.rev)
    dist = distinctive(rcorpus.load_corpus(commit))
    items, raw = load_items_and_queries(args.raw, commit)
    res = filter_items(items, raw, dist)
    kept = res["kept"]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "paraphrase-queries.jsonl").write_text("".join(json.dumps(q, sort_keys=True) + "\n" for q in kept))
    originals = [json.loads(line) for line in (args.originals.read_text().splitlines() if args.originals else [])]
    orig: dict[str, list[float]] = {}
    for q in originals:
        orig.setdefault(q["kind"], []).append(overlap_of(q["query"], q["answers"], dist)[0])
    report = {
        "commit": commit,
        "rules": {"top_terms": TOP_TERMS, "top_strict": TOP_STRICT, "max_overlap": MAX_OVERLAP},
        "written": {k: len(v) for k, v in res["before"].items()},
        "dropped": {f"{k}: {r}": n for (k, r), n in sorted(res["dropped"].items())},
        "kept": dict(Counter(q["kind"] for q in kept)),
        "kept_by_split": dict(Counter(f"{q['kind']}/{q['split']}" for q in kept)),
        "overlap_before_filter": {k: quantiles(v) for k, v in res["before"].items()},
        "overlap_after_filter": {k: quantiles(v) for k, v in res["after"].items()},
        "overlap_of_quoting_queries": {k: quantiles(v) for k, v in orig.items()},
    }
    (args.out / "paraphrase-report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("items")
    a.add_argument("--rev", required=True)
    a.add_argument("--round", type=int, default=2, help="round number when items of an earlier round exist in --out")
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("assemble")
    b.add_argument("--rev", required=True)
    b.add_argument("--raw", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument(
        "--originals", type=Path, help="queries.jsonl of make_queries.py, for the overlap of quoting queries"
    )
    args = ap.parse_args()
    {"items": cmd_items, "assemble": cmd_assemble}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
