#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Generate the retrieval query set from the repository itself, reproducibly at one commit.

    python3 bench/retrieval/make_queries.py --rev origin/main --out work/retrieval/queries.jsonl

No hand marking: the answers follow from git and from the sources.
  commit       subject of a non-merge commit (answers: the files it changed that exist at --rev)
  symbol-doc   the comment above a function, struct or class (answer: the file(s) defining that name)
  symbol-name  the identifier alone (same answers)
  heading      heading text of a Markdown file under docs/ or research/ (answer: the file(s) holding it)
`--paraphrases FILE` (JSON object, query id -> text) replaces the text of a query, for an offline paraphrase of the
classes that quote their answer. Every query carries `overlap`, the share of its terms found in the answer file, so a
class that quotes its answer is visible. 20 % of the ids are held out by hash; ids, order and output depend only on the
commit and the options, so the file hash printed at the end identifies the set.
"""

import argparse
import ast
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import rcorpus
import rlexical

SKIP_SUBJECT = re.compile(r"^(style|chore|bump)\b|\bformat(ting)?\b|\bclang-format\b", re.I)
PREFIX = re.compile(r"^\w+(\([^)]*\))?!?:\s*")
REFS = re.compile(r"\s*\(#\d+\)")
HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
MARKUP = re.compile(r"`|\*\*|\[([^\]]*)\]\([^)]*\)")
CXX_EXT = (".cpp", ".h", ".hip", ".mm", ".metal", ".cu", ".cuh", ".hpp", ".cc", ".c")
CXX_DEF = re.compile(r"^(?:template\s*<.*>\s*)?(?:[\w:<>,*&]+\s+)+\**&?(\w+)\s*\([^;]*$")
CXX_TYPE = re.compile(r"^(?:struct|class|enum(?: class)?)\s+(\w+)\b[^;]*$")
GO_DEF = re.compile(r"^func\s+(?:\([^)]*\)\s*)?(\w+)\s*\(|^type\s+(\w+)\s+(?:struct|interface)\b")
COMMENT = re.compile(r"^\s*//+\s?(.*)$")
MIN_WORDS = 6
MAX_PER_CLASS = 800
MAX_SYMBOL_FILES = 3


def qid(kind: str, key: str) -> str:
    return hashlib.sha256(f"{kind}\0{key}".encode()).hexdigest()[:12]


def split_of(query_id: str) -> str:
    return "holdout" if int(query_id[:8], 16) % 5 == 0 else "dev"


def commit_queries(commit: str, texts: dict[str, str]) -> list[dict]:
    log = rcorpus.git("log", "--no-merges", "--format=%x00%H%x01%s", "--name-status", commit).decode()
    out = []
    for block in log.split("\0")[1:]:
        head, _, rest = block.partition("\n")
        sha, _, subject = head.partition("\x01")
        changed = {line.split("\t")[-1] for line in rest.splitlines() if line[:1] in "AMR"}
        answers = sorted(p for p in changed if p in texts)
        text = REFS.sub("", PREFIX.sub("", subject)).strip()
        if (
            SKIP_SUBJECT.search(subject)
            or SKIP_SUBJECT.search(text)
            or not 1 <= len(changed) <= 5
            or not answers
            or len(text.split()) < 3
        ):
            continue
        out.append({"id": qid("commit", sha), "kind": "commit", "query": text, "answers": answers, "source": sha[:10]})
    return out


def comment_above(lines: list[str], index: int) -> str:
    block: list[str] = []
    for line in reversed(lines[:index]):
        match = COMMENT.match(line)
        if not match:
            break
        block.append(match.group(1))
    return " ".join(reversed(block)).strip()


def python_symbols(path: str, text: str) -> list[tuple[str, str]]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            doc = ast.get_docstring(node) or ""
            found.append((node.name, " ".join(doc.split("\n\n")[0].split())))
    return found


def native_symbols(path: str, text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    found = []
    for i, line in enumerate(lines):
        if not line or line[0] in " \t/#}*":
            continue
        if path.endswith(".go"):
            m = GO_DEF.match(line)
            name = (m.group(1) or m.group(2)) if m else None
        else:
            m = CXX_DEF.match(line) or CXX_TYPE.match(line)
            name = m.group(1) if m else None
        if name:
            found.append((name, comment_above(lines, i)))
    return found


def symbol_table(texts: dict[str, str]) -> dict[str, dict]:
    """name -> {files: set of defining files, doc: the longest comment found for it}."""
    table: dict[str, dict] = defaultdict(lambda: {"files": set(), "doc": ""})
    for path, text in texts.items():
        if path.endswith(".py"):
            found = python_symbols(path, text)
        elif path.endswith((*CXX_EXT, ".go")):
            found = native_symbols(path, text)
        else:
            continue
        for name, doc in found:
            entry = table[name]
            entry["files"].add(path)
            if len(doc.split()) > len(entry["doc"].split()):
                entry["doc"] = doc
    return table


def symbol_queries(texts: dict[str, str]) -> list[dict]:
    out = []
    for name, entry in symbol_table(texts).items():
        files = sorted(entry["files"])
        if len(name) < 4 or name.startswith("test_") or len(files) > MAX_SYMBOL_FILES:
            continue
        out.append(
            {"id": qid("symbol-name", name), "kind": "symbol-name", "query": name, "answers": files, "source": name}
        )
        if len(entry["doc"].split()) >= MIN_WORDS:
            out.append(
                {
                    "id": qid("symbol-doc", name),
                    "kind": "symbol-doc",
                    "query": entry["doc"],
                    "answers": files,
                    "source": name,
                }
            )
    return out


def clean_heading(text: str) -> str:
    text = MARKUP.sub(lambda m: m.group(1) or "", text)
    return re.sub(r"^\d+[.)]?\s+", "", text).strip()


def heading_queries(texts: dict[str, str]) -> list[dict]:
    holders: dict[str, set[str]] = defaultdict(set)
    for path, text in texts.items():
        if path.endswith(".md") and path.startswith(("docs/", "research/")):
            in_code = False
            for line in text.splitlines():
                in_code ^= line.startswith("```")
                match = None if in_code else HEADING.match(line)
                if match and len(clean_heading(match.group(2)).split()) >= 3:
                    holders[clean_heading(match.group(2))].add(path)
    return [
        {"id": qid("heading", h), "kind": "heading", "query": h, "answers": sorted(files), "source": h}
        for h, files in holders.items()
        if len(files) <= MAX_SYMBOL_FILES
    ]


def overlap(query: str, answers: list[str], texts: dict[str, str]) -> float:
    wanted = set(rlexical.terms(query))
    if not wanted:
        return 0.0
    have = set().union(*(set(rlexical.terms(texts[a])) for a in answers))
    return round(len(wanted & have) / len(wanted), 3)


def cap(queries: list[dict]) -> list[dict]:
    """At most MAX_PER_CLASS per kind, the ones with the smallest hash first, so the choice is reproducible."""
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for q in queries:
        by_kind[q["kind"]].append(q)
    kept = []
    for kind in sorted(by_kind):
        kept.extend(sorted(by_kind[kind], key=lambda q: q["id"])[:MAX_PER_CLASS])
    return kept


def build(rev: str, paraphrases: dict[str, str]) -> tuple[list[dict], str]:
    commit = rcorpus.resolve(rev)
    texts = rcorpus.load_corpus(commit)
    queries = cap(commit_queries(commit, texts) + symbol_queries(texts) + heading_queries(texts))
    for q in queries:
        q["query"] = paraphrases.get(q["id"], q["query"])
        q["overlap"] = overlap(q["query"], q["answers"], texts)
        q["split"] = split_of(q["id"])
    return sorted(queries, key=lambda q: (q["kind"], q["id"])), commit


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rev", default="origin/main")
    ap.add_argument("--out", type=Path, default=rcorpus.ROOT / "work/retrieval/queries.jsonl")
    ap.add_argument("--paraphrases", type=Path, help="JSON object: query id -> replacement text")
    args = ap.parse_args()
    paraphrases = json.loads(args.paraphrases.read_text()) if args.paraphrases else {}
    queries, commit = build(args.rev, paraphrases)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(q, sort_keys=True) + "\n" for q in queries)
    args.out.write_text(body)
    counts: dict[str, int] = defaultdict(int)
    for q in queries:
        counts[f"{q['kind']}/{q['split']}"] += 1
    print(f"commit {commit}\nsha256 {hashlib.sha256(body.encode()).hexdigest()}", file=sys.stderr)
    for key in sorted(counts):
        print(f"{key:24s} {counts[key]}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
