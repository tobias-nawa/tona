#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Blind judge on the local engine: labels the cases of a review file (review_build.py) present / missing / wrong.

    local_judge.py REVIEW.json OUT_LABELS.json --server HOST:PORT

One request per case and letter, greedy. The model sees the fact, the passages of one history and the rubric, never the
arm or the needle verdict. The output holds session text: keep it under work/.
"""

import argparse
import json
import re
import urllib.request
from pathlib import Path

RUBRIC = (
    "You judge whether a compacted version of a long coding-agent session still holds a fact.\n"
    "Fact (said earlier in the session):\n{fact}\n{replacement}\n"
    "Passages of the compacted version that mention its subject:\n{passages}\n\n"
    "Answer with one word and a short reason after a dash.\n"
    "present: the passages state the fact correctly (with a replacement: they state the replacement, the current "
    "value). A paraphrase counts; the identifiers do not have to appear.\n"
    "missing: the passages do not state the fact at all.\n"
    "wrong: the passages state something that contradicts the fact or is out of date (the old value of a replaced "
    "fact, or the right words about another subject).\nAnswer:"
)


def ask(server, prompt):
    body = {"model": "tona", "max_tokens": 60, "temperature": 0, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(
        f"http://{server}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["choices"][0]["message"].get("content") or ""


def label_of(answer):
    m = re.search(r"\b(present|missing|wrong)\b", answer.lower())
    return m.group(1) if m else "missing"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("review")
    ap.add_argument("out")
    ap.add_argument("--server", required=True)
    a = ap.parse_args()
    cases = json.loads(Path(a.review).read_text(encoding="utf-8"))
    out = {}
    for case in cases:
        truth = case["truth"]
        replacement = f"Later replaced by: {truth['replacement']}" if "replacement" in truth else ""
        out[case["id"]] = {}
        for letter, passages in case["histories"].items():
            prompt = RUBRIC.format(
                fact=truth["fact"], replacement=replacement, passages="\n".join("- " + p for p in passages)
            )
            answer = ask(a.server, prompt)
            out[case["id"]][letter] = {"label": label_of(answer), "why": answer.strip()[:120]}
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
