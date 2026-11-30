#!/usr/bin/env python3
"""Turn a captured agent session (requests.jsonl, OpenAI chat requests) into the message list of the replay rig.

The capture holds one harness compaction: the requests before it carry the full history, the requests after it start
from the harness summary. The uncompacted history is the last request before the compaction plus everything the final
request added after the scaffold (system message, user note and summary) that the post-compaction requests start
with.

Output: JSON list of {"role", "content", "calls": [{"id", "name", "args"}]} and, with --summary-out, the harness
summary text (the third message of the first request after the compaction). The output holds session content:
keep it under work/, never commit it.

    capture_to_messages.py SESSION_DIR OUT.json [--compaction-index N] [--scaffold 3] [--clip-results CHARS]
"""

import argparse
import json
import sys
from pathlib import Path


def clip_result(text, limit):
    """First two thirds and last third of a long tool result: what the compaction of the captured harness does."""
    if limit <= 0 or len(text) <= limit:
        return text
    head, tail = limit * 2 // 3, limit // 3
    return f"{text[:head]}\n[... {len(text) - head - tail} characters left out ...]\n{text[-tail:]}"


def convert(m, clip=0):
    calls = []
    for c in m.get("tool_calls") or []:
        fn = c.get("function", {})
        raw = fn.get("arguments", "{}")
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            args = {"raw": raw}
        calls.append({"id": c.get("id", ""), "name": fn.get("name", ""), "args": args})
    content = m.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
    if m["role"] == "tool":
        content = clip_result(content, clip)
    return {"role": m["role"], "content": content, "calls": calls}


def load_requests(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line)["request"]["messages"] for line in f if line.strip()]


def history(requests, compaction, scaffold):
    """Full history without the harness compaction: last request before it, then what the final request added."""
    if not 0 < compaction < len(requests) - 1:
        raise ValueError("compaction index outside the capture")
    return requests[compaction - 1] + requests[-1][scaffold:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir")
    ap.add_argument("out")
    ap.add_argument("--compaction-index", type=int)
    ap.add_argument("--scaffold", type=int, default=3)
    ap.add_argument("--summary-out")
    ap.add_argument("--clip-results", type=int, default=0, help="characters a tool result may keep (0: all)")
    a = ap.parse_args()
    d = Path(a.session_dir)
    requests = load_requests(d / "requests.jsonl")
    compaction = a.compaction_index
    if compaction is None:
        compaction = json.loads((d / "labels.json").read_text(encoding="utf-8"))["compaction_request_index"][0]
    msgs = [convert(m, a.clip_results) for m in history(requests, compaction, a.scaffold)]
    Path(a.out).write_text(json.dumps(msgs, separators=(",", ":")), encoding="utf-8")
    if a.summary_out:
        Path(a.summary_out).write_text(requests[compaction + 1][2].get("content", ""), encoding="utf-8")
    print(f"{len(msgs)} messages", file=sys.stderr)


if __name__ == "__main__":
    main()
