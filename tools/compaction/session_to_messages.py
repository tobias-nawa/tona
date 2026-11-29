#!/usr/bin/env python3
"""Turn a recorded agent session (JSON lines, one event per line) into the message list the replay rig reads.

Input: the session file of a coding agent (user, assistant and tool-result events). Output: a JSON list of
{"role": "user|assistant|tool", "content": str, "calls": [{"id", "name", "args"}], "ts": "<iso time>"}.
Thinking blocks, side-chain events, meta events and the harness's own compaction summaries are dropped: the result
is the history as the agent saw it, without any compaction. The output holds session content: keep it under work/,
never commit it.

    session_to_messages.py SESSION.jsonl OUT.json [--max-result-chars N]
"""

import argparse
import json
import sys


def text_of(content):
    if isinstance(content, str):
        return content
    parts = []
    for b in content or []:
        if isinstance(b, dict) and b.get("type") == "text":
            parts.append(b.get("text", ""))
    return "\n".join(parts)


def clip(s, n):
    return s if len(s) <= n else s[: n * 2 // 3] + f"\n[... {len(s) - n} characters left out ...]\n" + s[-(n // 3) :]


def user_messages(ev, max_chars):
    if ev.get("isMeta") or ev.get("isCompactSummary") or ev.get("isSidechain"):
        return []
    content = ev["message"]["content"]
    if isinstance(content, list) and any(b.get("type") == "tool_result" for b in content):
        return [
            {"role": "tool", "content": clip(text_of(b.get("content")), max_chars), "calls": [], "ts": ev["timestamp"]}
            for b in content
            if b.get("type") == "tool_result"
        ]
    text = text_of(content)
    return [{"role": "user", "content": text, "calls": [], "ts": ev["timestamp"]}] if text.strip() else []


def add_assistant(out, ev):
    """Assistant events arrive one content block per event; blocks of one request merge into one message."""
    msg = ev["message"]
    rid = ev.get("requestId") or msg.get("id")
    if not (out and out[-1]["role"] == "assistant" and out[-1].get("_rid") == rid and rid):
        out.append({"role": "assistant", "content": "", "calls": [], "ts": ev["timestamp"], "_rid": rid})
    cur = out[-1]
    for b in msg.get("content", []):
        if b.get("type") == "text" and b.get("text", "").strip():
            cur["content"] += ("\n" if cur["content"] else "") + b["text"]
        elif b.get("type") == "tool_use":
            cur["calls"].append({"id": b.get("id", ""), "name": b.get("name", ""), "args": b.get("input", {})})
    cur["ts_end"] = ev["timestamp"]


def convert(path, max_chars):
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("type") == "assistant" and not ev.get("isSidechain"):
                add_assistant(out, ev)
            elif ev.get("type") == "user":
                out.extend(user_messages(ev, max_chars))
    keep = [m for m in out if m["content"] or m["calls"]]
    for m in keep:
        m.pop("_rid", None)
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("out")
    ap.add_argument("--max-result-chars", type=int, default=20000)
    a = ap.parse_args()
    msgs = convert(a.session, a.max_result_chars)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(msgs, fh)
    chars = sum(len(m["content"]) + sum(len(json.dumps(c["args"])) for c in m["calls"]) for m in msgs)
    print(f"{len(msgs)} messages, {chars} characters (about {chars // 4} tokens)", file=sys.stderr)


if __name__ == "__main__":
    main()
