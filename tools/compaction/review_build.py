#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Review files for a blind judge: does a compacted history still hold each planted fact, whatever the wording?

For every fact of a session, every budget and every arm the file shows the passages of the compacted history that
mention the fact's subject (words of the source statement, not only the tag), arm names hidden behind random letters,
the order shuffled per case. The key (letter to arm, the needle verdicts) goes to a separate file that the judge never
sees. The output holds session text: keep it under work/, never commit it.

    review_build.py OUT_DIR --curve-root work/round/curveS/out --sessions s1,s2,s3 --budgets 4000,16000,32000 \
        --messages "work/round/synth/{s}.json" --labels "work/round/synth/{s}.labels.json" --arms engine,harness
        [--seed 7]
"""

import argparse
import glob
import json
import random
import re
from pathlib import Path

STOP = set(
    [
        "the",
        "a",
        "an",
        "of",
        "in",
        "at",
        "to",
        "is",
        "are",
        "was",
        "were",
        "for",
        "and",
        "or",
        "not",
        "this",
        "that",
        "it",
        "as",
        "be",
        "by",
        "on",
        "with",
        "from",
        "will",
        "have",
        "has",
    ]
)
TAGGED = re.compile(r"[A-Za-z]+_[0-9a-f]{4,}|[a-z]{2,3}_[0-9a-f]{6}")
PASSAGE_CHARS = 450


def compacted_text(directory):
    events = sorted(glob.glob(directory + "/event-*.json"))
    if not events:
        return None
    ev = json.loads(Path(events[-1]).read_text(encoding="utf-8"))
    return "\n".join(
        m["content"] + (json.dumps(m["calls"]) if m["calls"] else "") for m in ev["messages"] if m["role"] != "system"
    )


def subject_terms(statement):
    tags = set(TAGGED.findall(statement))
    words = {w for w in re.findall(r"[a-z][a-z\-]{3,}", TAGGED.sub(" ", statement).lower()) if w not in STOP}
    return words, tags


def passages(text, statement, limit=3):
    """The pieces of the text that mention the subject: tag hits first, then those with at least two subject words."""
    words, tags = subject_terms(statement)
    scored = []
    for part in re.split(r"\n+", text):
        low = part.lower()
        score = 3 * sum(1 for t in tags if t in part) + sum(1 for w in words if w in low)
        if score >= 2 or any(t in part for t in tags):
            scored.append((score, part))
    scored.sort(key=lambda x: -x[0])
    out = []
    for _, part in scored[:limit]:
        hit = min([part.find(t) for t in tags if t in part] or [0])
        start = max(0, hit - PASSAGE_CHARS // 3)
        out.append(part[start : start + PASSAGE_CHARS])
    return out or ["(no passage mentions the subject)"]


def needle_verdict(fact, text):
    if fact["class"] == "keep":
        return "present" if all(n in text for n in fact["needles"]) else "missing"
    if all(n in text for n in fact.get("new", [])):
        return "present"
    return "stale" if all(n in text for n in fact["old"]) else "missing"


def statement_of(msgs, idx, needles=()):
    """The source message of a fact; when it holds more than the fact (a first message with all the rules), only the
    stretch around the needle, so that the judge is asked about one thing."""
    m = msgs[idx]
    text = (m["content"] + (" " + json.dumps(m["calls"]) if m["calls"] else "")).strip()
    hit = next((text.find(n) for n in needles if n in text), -1)
    if len(text) > 500 and hit >= 0:
        start = max(
            0, text.rfind(". ", 0, hit) + 2, text.rfind(")", 0, hit) - 80 if text.rfind(". ", 0, hit) < 0 else 0
        )
        end = text.find(". ", hit)
        return text[start : (end + 1 if end > 0 else hit + 300)][:500].strip()
    return text[:700]


def cases_of(session, msgs, labels, texts, rng):
    out = []
    for f in labels["facts"]:
        if f["class"] not in ("keep", "superseded") or ("needles" not in f and "new" not in f):
            continue
        if f["class"] == "superseded" and "new" not in f:
            continue
        needles = f["needles"] if f["class"] == "keep" else f["old"]
        truth = {"fact": statement_of(msgs, f["msg"] if f["class"] == "keep" else f["msg_old"], needles)}
        if f["class"] == "superseded":
            truth["replacement"] = statement_of(msgs, f["msg_new"], f["new"])
        statement = truth["fact"] + " " + truth.get("replacement", "")
        arms = list(texts)
        rng.shuffle(arms)
        letters = dict(zip("ABCDEFG", arms, strict=False))
        out.append(
            {
                "class": f["class"], "kind": f["kind"], "session": session, "truth": truth, "fact": f["id"],
                "letters": letters,
                "passages": {k: passages(texts[a], statement) for k, a in letters.items()},
                "needle": {a: needle_verdict(f, texts[a]) for a in texts},
            }
        )  # fmt: skip
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--curve-root", required=True)
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--messages", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--budgets", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tag", default="syn")
    a = ap.parse_args()
    rng, out = random.Random(a.seed), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for b in a.budgets.split(","):
        cases = []
        for s in a.sessions.split(","):
            msgs = json.loads(Path(a.messages.format(s=s)).read_text(encoding="utf-8"))
            labels = json.loads(Path(a.labels.format(s=s)).read_text(encoding="utf-8"))
            texts = {arm: compacted_text(f"{a.curve_root}/{s}/{arm}-{b}") for arm in a.arms.split(",")}
            texts = {k: v for k, v in texts.items() if v is not None}
            if len(texts) == len(a.arms.split(",")):
                cases += cases_of(s, msgs, labels, texts, rng)
        rng.shuffle(cases)
        for i, c in enumerate(cases):
            c["id"] = f"{a.tag}-{b}-{i:03d}"
        review = [{"id": c["id"], "truth": c["truth"], "histories": c["passages"]} for c in cases]
        Path(out / f"{a.tag}-{b}.review.json").write_text(
            json.dumps(review, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        Path(out / f"{a.tag}-{b}.key.json").write_text(
            json.dumps(cases, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        print(b, len(cases), "cases")


if __name__ == "__main__":
    main()
