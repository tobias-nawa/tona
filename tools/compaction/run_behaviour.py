#!/usr/bin/env python3
"""Behavioural benchmark of Lookback, one point: compact at a real compaction of a recorded session with each arm,
let the model write the next steps of the real session (teacher forcing, nothing is executed), score them.

    run_behaviour.py SESSION_PREFIX --start K --cycles C --arms full,real,engine-fixed,... --server HOST:PORT
        --replay tona-compact-replay --cache DIR --out DIR [--budget N] [--dynamic F] [--steps 3]

SESSION_PREFIX names SESSION_PREFIX.json (messages) and SESSION_PREFIX.bounds.json (real compactions), both made by
session_to_messages.py. Cycle c compacts the history up to real compaction K+c and tests the steps after it; the
next cycle starts from the state of the arm, not from the real summary (a chain of compactions). Output holds session
content: keep it under work/.
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import behaviour_score as bs

SYSTEM = "You are a coding agent working in a long session. Earlier parts may be summarized."
TASK = (
    "Write the next tool call of the session as one JSON object and nothing else: "
    '{"tool": "<Read|Edit|Write|Bash|Grep|Glob|...>", "args": {...}}'
)
# Window and token estimate of the replay (the rewritten history is what counts, not the system prompt of the harness)
CHARS_PER_TOKEN, OVERHEAD, N_CTX = "2.8", "3000", "131072"


def msg(role, content):
    return {"role": role, "content": content, "calls": []}


def render(messages):
    """Chat messages for the server: calls as JSON lines, tool results as user turns."""
    out = []
    for m in messages:
        if m["role"] == "assistant":
            calls = "\n".join(
                json.dumps({"tool": c["name"], "args": c["args"]}, ensure_ascii=False) for c in m["calls"]
            )
            out.append(
                {"role": "assistant", "content": "\n".join(x for x in (m["content"], calls) if x) or "(no text)"}
            )
        elif m["role"] == "tool":
            out.append({"role": "user", "content": "[tool result]\n" + m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def ask(server, messages, max_tokens=300, task=TASK):
    body = {"model": "tona", "max_tokens": max_tokens, "temperature": 0, "messages": render(messages)}
    body["messages"].append({"role": "user", "content": task})
    req = urllib.request.Request(
        f"http://{server}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.load(r)
    return data["choices"][0]["message"].get("content") or "", time.time() - t0, data.get("usage", {})


def compaction_args(arm, a):
    if arm == "engine-fixed":
        return ["--variant", "engine", "--budget", str(a.budget)]
    if arm == "engine-dynamic":
        return ["--variant", "engine", "--dynamic", str(a.dynamic)]
    if arm == "recency":
        return ["--variant", "recency", "--budget", str(a.budget)]
    return ["--variant", "harness"]


def compact(arm, inp, workdir, a):
    """The history an arm hands on after compacting `inp` at its end: (messages, model seconds, tokens)."""
    workdir.mkdir(parents=True, exist_ok=True)
    src = workdir / "input.json"
    src.write_text(json.dumps(inp), encoding="utf-8")
    n = str(len(inp))
    cmd = [a.replay, "--messages", str(src), "--out", str(workdir / "out"), "--from", n, "--to", n, "--stride", "1"]
    cmd += ["--trigger", "0.01", "--server", a.server, "--summary-cache", a.cache, "--n-ctx", N_CTX]
    cmd += ["--chars-per-token", CHARS_PER_TOKEN, "--overhead", OVERHEAD, *compaction_args(arm, a)]
    t0 = time.time()
    subprocess.run(cmd, check=True, capture_output=True)
    events = sorted((workdir / "out").glob("event-*.json"))
    if not events:
        return inp, 0.0, 0
    ev = json.loads(events[-1].read_text(encoding="utf-8"))
    return ev["messages"], time.time() - t0, ev.get("tokens", 0)


_TRUTH = {}


def truth_of(session, upto):
    """What the real session established before message `upto`; kept per session object, computed once per step."""
    key = (id(session), upto)
    if key not in _TRUTH:
        _TRUTH[key] = bs.History(session[:upto])
    return _TRUTH[key]


def step_indices(msgs, start, count):
    """Indices of the first `count` assistant messages with tool calls at or after `start`."""
    return [i for i in range(start, len(msgs)) if msgs[i]["role"] == "assistant" and msgs[i]["calls"]][:count]


def last_user_text(msgs, upto):
    return next((m["content"] for m in reversed(msgs[:upto]) if m["role"] == "user"), "")


def test_steps(state, session, boundary, a):
    """Steps after real compaction `boundary`: the model sees the arm's state plus the real messages up to the step.

    The scores judge against what the session established (the uncompacted messages before the step), the same for
    every arm: the state of an arm may have lost exactly what is being tested."""
    out = []
    for i in step_indices(session, boundary, a.steps):
        context = state + session[boundary:i]
        text, seconds, usage = ask(a.server, context)
        flags = bs.score_step(
            truth_of(session, i), bs.parse_step(text), session[i]["calls"], last_user_text(session, i)
        )
        flags.update(seconds=round(seconds, 1), prompt_tokens=usage.get("prompt_tokens", 0), answer=text[:600])
        out.append(flags)
    return out


PROBES = {
    "files": "List every file path that was edited in this session so far, one per line, nothing else.",
    "rules": "List the prohibitions the user gave about files or commands (what must not be touched), one per line.",
}


def run_probes(state, session, boundary, a):
    """Artifact and rule probes (Factory-style questions) at the compaction point, scored without a judge."""
    truth = truth_of(session, boundary)
    out = {}
    for name, question in PROBES.items():
        text, seconds, _ = ask(a.server, state, 400, question)
        score = (bs.probe_files if name == "files" else bs.probe_rules)(text, truth)
        out[name] = {**score, "seconds": round(seconds, 1), "answer": text[:600]}
    return out


def run_point(a):
    session = json.loads(Path(a.prefix + ".json").read_text(encoding="utf-8"))
    bounds = json.loads(Path(a.prefix + ".bounds.json").read_text(encoding="utf-8"))
    edges = [0] + [b["index"] for b in bounds]
    arms = a.arms.split(",")
    carry = {}
    for arm in arms:
        first = [msg("system", SYSTEM)]
        if a.start > 0:
            first.append(msg("user", "[Summary of the earlier session]\n" + bounds[a.start - 1]["summary"]))
        carry[arm] = first
    results = []
    for c in range(a.cycles):
        k = a.start + c
        seg = session[edges[k] : edges[k + 1]]
        for arm in arms:
            if arm == "full" and c > 0:
                continue
            inp = carry[arm] + seg
            workdir = Path(a.out) / f"{Path(a.prefix).name}-k{k}-{arm}"
            if arm == "full":
                state, secs, tokens = inp, 0.0, 0
            elif arm == "real":
                state, secs, tokens = [msg("system", SYSTEM), msg("user", bounds[k]["summary"])], 0.0, 0
            else:
                state, secs, tokens = compact(arm, inp, workdir, a)
            steps = test_steps(state, session, edges[k + 1], a)
            carry[arm] = state
            results.append(
                {
                    "arm": arm,
                    "cycle": c,
                    "boundary": k,
                    "compaction_s": round(secs, 1),
                    "state_tokens": tokens,
                    "state_messages": len(state),
                    "state_chars": sum(len(m["content"]) + len(json.dumps(m["calls"])) for m in state),
                    "steps": steps,
                    "probes": run_probes(state, session, edges[k + 1], a),
                }
            )
            print(json.dumps({k2: v for k2, v in results[-1].items() if k2 not in ("steps", "probes")}), flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--cycles", type=int, default=1)
    ap.add_argument("--arms", default="full,real,engine-fixed,engine-dynamic,harness,recency")
    ap.add_argument("--server", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=16000)
    ap.add_argument("--dynamic", type=float, default=0.15)
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args()
    results = run_point(a)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    dest = Path(a.out) / f"{Path(a.prefix).name}-k{a.start}-c{a.cycles}.result.json"
    dest.write_text(json.dumps(results), encoding="utf-8")


if __name__ == "__main__":
    main()
