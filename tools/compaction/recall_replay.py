# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Replay of recorded agent sessions through the recall probe, to read what the search brings back.

Input: request dumps (Anthropic message format) of a recorded session; per session the dump with the most messages is
used. Every real user request after the first sections is a query against the part of the session before it, with all
sections but the last three treated as archived (an upper bound for what recall could offer: in a live session
only the compacted part is archived). The probe runs once with the shipped word search and once with the options;
the report lists per request what each setting would add, with the first words of every section, so a human can judge
whether it was useful.

Usage: recall_replay.py --probe PROBE --out DIR [--setting "label=probe args" ...] DUMPDIR [DUMPDIR ...]
The setting "plain" (no probe arguments) is always run first.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

NOISE = ("<system-reminder>", "This session is being continued", "[SUGGESTION MODE")


def text_of(blocks):
    if isinstance(blocks, str):
        return blocks
    out = []
    for b in blocks:
        if b.get("type") == "text":
            out.append(b.get("text", ""))
        elif b.get("type") == "tool_result":
            c = b.get("content", "")
            out.append(c if isinstance(c, str) else "".join(x.get("text", "") for x in c if isinstance(x, dict)))
    return "\n".join(out)


def user_parts(content):
    """(tool results, text) of a user message."""
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
    tools = [b for b in blocks if b.get("type") == "tool_result"]
    text = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text" and b.get("text", "").strip())
    return tools, text


def assistant_message(content):
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
    return {
        "role": "assistant",
        "content": "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text"),
        "calls": [
            {"id": b.get("id", ""), "name": b.get("name", ""), "args": b.get("input", {})}
            for b in blocks
            if b.get("type") == "tool_use"
        ],
    }


def convert(messages):
    """(flat messages for the probe, indexes of real user requests)."""
    out, requests = [], []
    for m in messages:
        if m["role"] == "assistant":
            out.append(assistant_message(m["content"]))
        elif m["role"] == "user":
            tools, text = user_parts(m["content"])
            out.extend({"role": "tool", "content": text_of([b]), "call_id": b.get("tool_use_id", "")} for b in tools)
            if text.strip():
                if not text.lstrip().startswith(NOISE):
                    requests.append(len(out))
                out.append({"role": "user", "content": text})
    return out, requests


def longest(dumpdir):
    best = None
    for f in sorted(Path(dumpdir).glob("*.json")):
        d = json.loads(f.read_text())
        n = len(d.get("messages", []))
        if best is None or n > best[0]:
            best = (n, d["messages"])
    return best[1] if best else []


def excerpt(msgs, sec, width=200):
    parts = []
    for m in msgs[sec["first"] : sec["last"] + 1]:
        t = " ".join(m["content"].split())
        if t:
            parts.append(f"{m['role'][0]}:{t[:width]}")
        if len(" ".join(parts)) > width * 2:
            break
    return " | ".join(parts)[: width * 3]


def model_calls(flat):
    """Indexes at which the model is called: after a user message or a tool result (the request ends there)."""
    return [i for i in range(1, len(flat) + 1) if flat[i - 1]["role"] in ("user", "tool")]


def replay_session(binary, name, messages, out, settings):
    """One probe run per model call, with the query the engine builds itself (newest user message and what follows)."""
    flat, user_requests = convert(messages)
    firsts = set(user_requests)
    rows, lines = [], [f"## {name}: {len(flat)} messages\n"]
    for k, at in enumerate(model_calls(flat)):
        if at < 8:
            continue
        cases = out / f"{name}.{k}.json"
        cases.write_text(
            json.dumps(
                {
                    "messages": flat[:at],
                    "queries": [{"id": "q", "auto": True}],
                    "query_in_messages": True,
                }
            )
        )
        row = {"session": name, "call": k, "at": at, "new_user_request": (at - 1) in firsts}
        lines.append(f"### call {k} (messages {at}){' NEW REQUEST' if row['new_user_request'] else ''}")
        for label, extra in settings.items():
            dest = out / f"{name}.{k}.{label}.json"
            subprocess.run([str(binary), str(cases), str(dest), *extra], check=True)
            res = json.loads(dest.read_text())
            dest.unlink()
            r = res["queries"][0]
            row[label] = {"taken": [(t["first"], t["last"]) for t in r["taken"]], "tokens": r["tokens"]}
            lines.append(f"- {label}: {len(r['taken'])} sections, {r['tokens']} tokens")
            lines.extend(f"  - {s['first']}-{s['last']} cover {s['cover']:.2f}: {excerpt(flat, s)}" for s in r["taken"])
        rows.append(row)
        cases.unlink()
    return rows, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument(
        "--setting",
        action="append",
        default=[],
        metavar="LABEL=ARGS",
        help='probe arguments of one setting, e.g. "words=--unicode 1 --shared-start 1"',
    )
    ap.add_argument("dumps", nargs="+", type=Path)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    settings = {"plain": []}
    for item in a.setting:
        label, _, args = item.partition("=")
        settings[label] = args.split()
    rows, lines = [], []
    for d in a.dumps:
        r, ln = replay_session(a.probe, d.parent.name + "-" + d.name, load_session(d), a.out, settings)
        rows += r
        lines += ln
    (a.out / "replay.json").write_text(json.dumps(rows))
    (a.out / "replay.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} model calls")
    for label in settings:
        fired = sum(1 for r in rows if r[label]["taken"])
        tok = sum(r[label]["tokens"] for r in rows) / max(len(rows), 1)
        print(f"{label:<12} recalls something in {fired} calls, {tok:.0f} tokens added per call on average")
    return 0


def load_session(d):
    return longest(d / "dump" if (d / "dump").is_dir() else d)


if __name__ == "__main__":
    sys.exit(main())
