#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Recall probes for compaction events, scored automatically against the uncompacted history.

For each event file written by tona-compact-replay the history that was replaced is found (everything before the
longest common suffix of the original and the compacted messages). The probes ask, per category, how many of the
items that exist only in the replaced part are still present in the compacted text:

  paths_edited / paths_read: file paths of tool calls (edit-like tool names, other tools)
  symbols: identifiers the model used in calls or answers at least three times
  goal: key terms of the first user message
  rules: user messages that contain an instruction about how to work
  decisions: assistant sentences that state a choice
  last_error: the newest error line of a tool result

With --labels (the sidecar of synth_session.py) the planted facts are scored per class on the same events:

  keep: share of the facts that are in the replaced part and still in the compacted text
  fade: share kept (information only, dropping is allowed)
  superseded: the new value present; stale = the old value present while the new one is missing (worse than missing)
  returns: at the checkpoint events right after the topic came back, the share of its facts present

Usage: probes.py MESSAGES.json EVENT_DIR [EVENT_DIR ...] [--labels FILE]  (a table per directory, JSON with --json)
"""

import argparse
import glob
import json
import re
import statistics

PATH_KEYS = ("file_path", "path", "filePath", "filename", "file", "notebook_path")
EDIT_WORDS = ("edit", "write", "patch", "replace", "create", "apply")
RULE_RE = re.compile(r"\b(never|always|do not|don't|must|should not|shouldn't|only|prefer|make sure|use)\b", re.I)
DECISION_RE = re.compile(r"\b(decided|decision|instead of|chose|will use|going with|settled on)\b", re.I)
SYMBOL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:_[A-Za-z0-9]+|(?<=[a-z])[A-Z][a-z0-9]+)[A-Za-z0-9_]*")
ERROR_RE = re.compile(r"(error|failed|traceback|panic|exception)", re.I)


def terms(text, min_len=4):
    return {w for w in re.findall(r"[a-z0-9_]+", text.lower()) if len(w) >= min_len and not w.isdigit()}


def text_of(msg):
    return msg["content"] + "\n" + "\n".join(f"{c['name']} {json.dumps(c['args'])}" for c in msg.get("calls", []))


def replaced_part(orig, comp):
    """Original messages before the verbatim tail of the compacted history."""
    n = 0
    while (
        n < min(len(orig), len(comp))
        and orig[-1 - n]["role"] == comp[-1 - n]["role"]
        and orig[-1 - n]["content"] == comp[-1 - n]["content"]
    ):
        n += 1
    return orig[: len(orig) - n], n


def call_paths(msgs):
    edited, read = set(), set()
    for m in msgs:
        for c in m.get("calls", []):
            target = edited if any(w in c["name"].lower() for w in EDIT_WORDS) else read
            for k in PATH_KEYS:
                if isinstance(c["args"].get(k), str):
                    target.add(c["args"][k])
    return edited, read


def present(item, comp_text):
    return item in comp_text or item.rsplit("/", 1)[-1] in comp_text


def term_recall(text, comp_terms, need=0.6):
    t = terms(text)
    return bool(t) and len(t & comp_terms) / len(t) >= need


def symbol_counts(old):
    counts = {}
    for m in old:
        if m["role"] == "assistant":
            for s in set(SYMBOL_RE.findall(text_of(m))):
                counts[s] = counts.get(s, 0) + 1
    return counts


def decision_sentences(old):
    out = []
    for m in old:
        if m["role"] != "assistant":
            continue
        for s in re.split(r"(?<=[.!?])\s+|\n", m["content"]):
            if DECISION_RE.search(s) and 30 < len(s.strip()) < 240:
                out.append(s.strip())
    return out


def error_lines(old):
    lines = (ln for m in old if m["role"] == "tool" for ln in m["content"].splitlines())
    return [ln for ln in lines if ERROR_RE.search(ln) and len(ln) > 12]


def ground_truth(old):
    edited, read = call_paths(old)
    counts = symbol_counts(old)
    users = [m["content"] for m in old if m["role"] == "user"]
    return {
        "paths_edited": sorted(edited),
        "paths_read": sorted(read - edited),
        "symbols": sorted(s for s, n in counts.items() if n >= 3 and len(s) >= 6)[:300],
        "goal": users[:1],
        "rules": [u for u in users if RULE_RE.search(u) and len(u) < 600][:40],
        "decisions": decision_sentences(old)[-40:],
        "last_error": error_lines(old)[-1:],
    }


def score(old, comp, tail_len):
    """(hits, total) per category over the items that the verbatim tail does not already contain."""
    truth = ground_truth(old)
    tail = comp[len(comp) - tail_len :] if tail_len else []
    text = "\n".join(text_of(m) for m in comp)
    tail_text = "\n".join(text_of(m) for m in tail)
    ct, tt = terms(text, 3), terms(tail_text, 3)
    out = {}
    for k in ("paths_edited", "paths_read", "symbols"):
        items = [i for i in truth[k] if not present(i, tail_text)]
        out[k] = (sum(present(i, text) for i in items), len(items))
    for k in ("goal", "rules", "decisions"):
        items = [i for i in truth[k] if not term_recall(i, tt)]
        out[k] = (sum(term_recall(i, ct) for i in items), len(items))
    items = [i for i in truth["last_error"] if i[:80] not in tail_text]
    out["last_error"] = (sum(i[:80] in text for i in items), len(items))
    return out


def load_event(path, orig, labels=None):
    with open(path, encoding="utf-8") as fh:
        ev = json.load(fh)
    old, tail_len = replaced_part(orig[: ev["end"]], ev["messages"])
    res = score(old, ev["messages"], tail_len)
    if labels:
        res["_labels"] = label_scores(labels, ev, len(old))
    keys = ("tokens", "stall_s", "model_s", "sections_old", "sections_kept", "digests")
    res["_meta"] = {k: ev[k] for k in keys if k in ev}
    res["_meta"]["replaced_messages"] = len(old)
    return res


def has_all(needles, text):
    return all(n in text for n in needles)


def label_scores(labels, ev, replaced_len):
    """{class: (hits, total)} plus "stale" for one event; only facts that the compaction replaced count."""
    text = "\n".join(text_of(m) for m in ev["messages"])
    out = {
        "keep": [0, 0],
        "fade": [0, 0],
        "superseded": [0, 0],
        "stale": [0, 0],
        "returns": [0, 0],
        "superseded_free": [0, 0],
        "stale_free": [0, 0],
        "scope": [0, 0],
    }
    checkpoint = {c["fact"] for c in labels.get("checkpoints", []) if c["end"] == ev["end"]}
    for f in labels["facts"]:
        if f["class"] in ("keep", "fade", "scope") and f["msg"] < replaced_len:
            tally(out[f["class"]], has_all(f["needles"], text))
        elif f["class"] == "superseded":
            score_superseded(out, f, text, (ev["end"], replaced_len))
        elif f["class"] == "returns" and f["id"] in checkpoint and f["msg"] < replaced_len:
            tally(out["returns"], has_all(f["needles"], text))
    return {k: tuple(v) for k, v in out.items()}


def score_superseded(out, f, text, bounds):
    end, replaced_len = bounds
    if "new" not in f or f["msg_new"] >= end or f["msg_old"] >= replaced_len:
        return
    new_in = has_all(f["new"], text)
    # Reversals in free words (no shared identifier) count apart: the anchor method cannot see them
    suffix = "_free" if f["kind"] == "paraphrase" else ""
    tally(out["superseded" + suffix], new_in)
    tally(out["stale" + suffix], has_all(f["old"], text) and not new_in)


def tally(pair, hit):
    pair[0] += bool(hit)
    pair[1] += 1


def aggregate(results):
    rows = {}
    for k in ("paths_edited", "paths_read", "symbols", "goal", "rules", "decisions", "last_error"):
        rec = [r[k][0] / r[k][1] for r in results if r[k][1]]
        rows[k] = (statistics.mean(rec), statistics.pstdev(rec) if len(rec) > 1 else 0.0, len(rec)) if rec else None
    return rows


def aggregate_labels(results):
    rows = {}
    for k in ("keep", "fade", "superseded", "stale", "returns", "superseded_free", "stale_free", "scope"):
        pairs = [r["_labels"][k] for r in results if "_labels" in r and r["_labels"][k][1]]
        rows[k] = (sum(h for h, _ in pairs) / sum(t for _, t in pairs), sum(t for _, t in pairs)) if pairs else None
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("messages")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--labels", help="sidecar of synth_session.py")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    with open(a.messages, encoding="utf-8") as fh:
        orig = json.load(fh)
    labels = None
    if a.labels:
        with open(a.labels, encoding="utf-8") as fh:
            labels = json.load(fh)
    report = {}
    for d in a.dirs:
        results = [load_event(p, orig, labels) for p in sorted(glob.glob(f"{d}/event-*.json"))]
        report[d] = {
            "events": len(results),
            "recall": aggregate(results),
            "labels": aggregate_labels(results) if labels else None,
            "tokens": statistics.mean(r["_meta"].get("tokens", 0) for r in results) if results else 0,
        }
    if a.json:
        print(json.dumps(report, indent=1))
        return
    for d, r in report.items():
        print(f"{d}: {r['events']} events, mean tokens after {r['tokens']:.0f}")
        for k, v in (r["labels"] or {}).items():
            print(f"  [{k:10s}]", "n/a" if v is None else f"{v[0]:.3f} (n={v[1]})")
        for k, v in r["recall"].items():
            print(f"  {k:13s}", "n/a" if v is None else f"{v[0]:.3f} +- {v[1]:.3f} (n={v[2]})")


if __name__ == "__main__":
    main()
