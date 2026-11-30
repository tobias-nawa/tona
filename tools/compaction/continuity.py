#!/usr/bin/env python3
"""Task continuity after a compaction: does the model take the same next step as with the uncompacted history?

For every event file of tona-compact-replay the model gets the uncompacted history up to the event and the compacted
one (greedy, same tool list, built from the tool names in the history) and answers with its next tool call. A pair
agrees when tool and target match (target: path, command, pattern or query of the call, first word for a command). The
recorded next step of the session is scored too (same rule), as a reference for how often the uncompacted model
would have taken it.

Usage: continuity.py MESSAGES.json EVENT_DIR --server HOST:PORT [--max-events N] [--json]
Needs a running server with the model; the uncompacted prompt can be as long as the whole history.
"""

import argparse
import glob
import json
import statistics
import urllib.request

TARGET_KEYS = ("file_path", "path", "filePath", "command", "pattern", "query", "url")


def tool_list(msgs):
    names = sorted({c["name"] for m in msgs for c in m.get("calls", [])})
    return [
        {"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object"}}} for n in names
    ]


def to_openai(msgs):
    """Messages as the chat API wants them; results follow their calls in order."""
    out, ids = [], []
    for m in msgs:
        if m["role"] == "assistant":
            calls = [
                {
                    "id": c["id"] or f"c{i}",
                    "type": "function",
                    "function": {"name": c["name"], "arguments": json.dumps(c["args"])},
                }
                for i, c in enumerate(m.get("calls", []))
            ]
            ids = [c["id"] for c in calls]
            msg = {"role": "assistant", "content": m["content"]}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": ids.pop(0) if ids else "c0", "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def next_step(server, msgs, tools):
    body = {"model": "tona", "messages": to_openai(msgs), "tools": tools, "temperature": 0, "max_tokens": 400}
    req = urllib.request.Request(
        f"http://{server}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=3600) as r:
        msg = json.load(r)["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    if not calls:
        return None
    return calls[0]["function"]["name"], json.loads(calls[0]["function"]["arguments"] or "{}")


def key_of(step):
    if not step:
        return None
    name, args = step
    for k in TARGET_KEYS:
        if isinstance(args.get(k), str) and args[k]:
            return name, args[k].split()[0] if k == "command" else args[k]
    return name, ""


def recorded_next(msgs, end):
    for m in msgs[end:]:
        if m["role"] == "assistant" and m.get("calls"):
            c = m["calls"][0]
            return key_of((c["name"], c["args"]))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("messages")
    ap.add_argument("events")
    ap.add_argument("--server", required=True)
    ap.add_argument("--max-events", type=int, default=1000)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    with open(a.messages, encoding="utf-8") as fh:
        orig = json.load(fh)
    rows = []
    for path in sorted(glob.glob(f"{a.events}/event-*.json"))[: a.max_events]:
        with open(path, encoding="utf-8") as fh:
            ev = json.load(fh)
        tools = tool_list(orig[: ev["end"]])
        full = key_of(next_step(a.server, orig[: ev["end"]], tools))
        comp = key_of(next_step(a.server, ev["messages"], tools))
        rec = recorded_next(orig, ev["end"])
        rows.append(
            {
                "event": path,
                "same_as_full": full == comp,
                "full_is_recorded": full == rec,
                "compacted_is_recorded": comp == rec,
                "tool_same": bool(full and comp and full[0] == comp[0]),
            }
        )
    summary = {
        k: statistics.mean(r[k] for r in rows) if rows else None
        for k in ("same_as_full", "tool_same", "full_is_recorded", "compacted_is_recorded")
    }
    summary["events"] = len(rows)
    print(json.dumps({"summary": summary, "rows": rows} if a.json else summary, indent=1))


if __name__ == "__main__":
    main()
