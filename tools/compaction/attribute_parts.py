#!/usr/bin/env python3
"""Which part of the compacted context holds each planted fact: the standing list, the overview or the sections?

For every keep or superseded fact of a session, the needles are looked up in the parts of the context message of the
last compaction event of a replay output directory. Two directories (before and after a change) show which part moved
which fact, so a fix can be credited to the part it changed. Output: one line per fact and the counts per part.

    attribute_parts.py --messages M.json --labels L.json --before DIR --after DIR
"""

import argparse
import glob
import json
from pathlib import Path

MARKS = (
    ("review", "## Session overview, written at this compaction"),
    ("standing", "## Standing context"),
    ("overview", "## Overview of all earlier work"),
    ("sections", "## Earlier work, oldest first"),
)


def parts_of(directory):
    """Text of the review overview, the standing list, the digest overview, the sections and the verbatim tail."""
    events = sorted(glob.glob(directory + "/event-*.json"))
    if not events:
        return None
    msgs = [m for m in json.loads(Path(events[-1]).read_text(encoding="utf-8"))["messages"] if m["role"] != "system"]
    head = msgs[0]["content"]
    cut = {name: head.find(mark) for name, mark in MARKS}
    present = sorted((at, name) for name, at in cut.items() if at >= 0)
    parts = {name: "" for name, _ in MARKS}
    for i, (at, name) in enumerate(present):
        parts[name] = head[at : present[i + 1][0] if i + 1 < len(present) else len(head)]
    parts["tail"] = "\n".join(m["content"] for m in msgs[1:])
    return parts


def held_by(fact, parts):
    needles = fact["needles"] if fact["class"] == "keep" else fact.get("new", [])
    return [name for name, text in parts.items() if needles and all(n in text for n in needles)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    a = ap.parse_args()
    facts = [
        f
        for f in json.loads(Path(a.labels).read_text(encoding="utf-8"))["facts"]
        if f["class"] in ("keep", "superseded") and ("needles" in f or "new" in f)
    ]
    before, after = parts_of(a.before), parts_of(a.after)
    if before is None or after is None:
        raise SystemExit("attribute_parts: no event in one of the directories")
    moved = {}
    for f in facts:
        b, n = held_by(f, before), held_by(f, after)
        print(f"{f['id']} {f['class']}: before {b or 'none'} -> after {n or 'none'}")
        if b != n:
            key = (tuple(b) or ("none",), tuple(n) or ("none",))
            moved[key] = moved.get(key, 0) + 1
    for (b, n), count in sorted(moved.items(), key=lambda x: -x[1]):
        print(f"moved {count}: {'+'.join(b)} -> {'+'.join(n)}")


if __name__ == "__main__":
    main()
