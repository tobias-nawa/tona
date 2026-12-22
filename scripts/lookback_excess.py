# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Steps-independent Lookback measure from a run directory (server.log plus dump/*.json).

Per request of the main stream (the stream with most requests, keyed by the system prompt):
  new_i    = estimated tokens of client messages never seen in an earlier request of the stream
  excess_i = max(0, computed_i - new_i)   tokens computed again (or injected by Lookback: summaries, recalls)
tokens per char come from the append-only pairs of the run (engine reused the whole previous prompt):
  ratio = sum(prompt_i - prompt_{i-1}) / sum(chars of new messages_i).
Cause of an excess request: 'client' when the client changed a message the previous request already had
(its own compaction or edit), 'engine' when the client history only appended (cache miss or Lookback rewrite).
TTFT = the prefill seconds the server logs for each request (all requests, side requests too)."""

import glob
import hashlib
import json
import re
import sys
from collections import Counter

REQ = re.compile(
    r"^(\d\d:\d\d:\d\d) Request \[(\w+)\]: (\d+) prompt tokens(?: \((\d+) reused, (\d+) computed in ([\d.]+) (m?s))?"
)


def log_rows(path):
    rows = []
    with open(path, errors="replace") as f:
        lines = f.read().splitlines()
    for line in lines:
        m = REQ.match(line)
        if not m:
            continue
        p = int(m[3])
        r = int(m[4] or 0)
        c = int(m[5] or p)
        s = float(m[6] or 0) / (1000 if m[7] == "ms" else 1)
        rows.append(dict(t=m[1], label=m[2], prompt=p, reused=r, computed=c, ttft=s))
    return rows


def h(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k != "cache_control"}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def body_info(body):
    sysm = json.dumps(strip(body.get("system", "")))
    msgs = [(h(strip(m)), len(json.dumps(strip(m)))) for m in body.get("messages", [])]
    return h(sysm), msgs


def stream_pass(rows, bodies):
    """Per request: side or main, the characters of messages no earlier request had, and the cause of a change."""
    main = Counter(b[0] for b in bodies).most_common(1)[0][0]
    seen = set()
    prev = None
    out = []
    for i, (r, (k, msgs)) in enumerate(zip(rows, bodies, strict=True)):
        e = dict(i=i, **r, side=(k != main), newchars=0, cause="", prev_prompt=None)
        if k == main:
            e["newchars"] = sum(c for hh, c in msgs if hh not in seen)
            cur = [hh for hh, _ in msgs]
            if prev is not None:
                e["cause"] = "engine" if cur[: len(prev[0])] == prev[0] else "client"
                e["prev_prompt"] = prev[1]
            seen |= set(cur)
            prev = (cur, r["prompt"])
        out.append(e)
    return out


def tokens_per_char(out):
    """From the steps in which the engine reused the whole previous prompt, so the growth is only new text."""
    num = den = 0
    for e in out:
        pp = e["prev_prompt"]
        if pp is not None and e["reused"] >= pp - 20 and e["prompt"] > pp and e["newchars"]:
            num += e["prompt"] - pp
            den += e["newchars"]
    return num / den if den else 0.3


def analyse(rows, bodies):
    """rows: log rows of the dump-matched requests; bodies: parallel list of (syskey, [(hash, chars)])."""
    out = stream_pass(rows, bodies)
    ratio = tokens_per_char(out)
    for e in out:
        pp = e["prev_prompt"]
        first = pp is None and not e["side"]
        e["new"] = e["prompt"] if first else round(e["newchars"] * ratio)
        counted = pp is not None and not e["side"]
        e["excess"] = max(0, e["computed"] - e["new"]) if counted else 0
        e["rough"] = max(0, e["computed"] - max(0, e["prompt"] - pp)) if counted else 0
    return out, ratio


def total(out, key, keep=lambda e: True):
    return sum(e[key] for e in out if keep(e))


def summary(out, ratio):
    n = max(len(out), 1)
    return dict(
        n=len(out),
        side=total(out, "side"),
        computed=total(out, "computed"),
        sent=total(out, "prompt"),
        new=total(out, "new", lambda e: not e["side"]),
        excess=total(out, "excess"),
        excess_client=total(out, "excess", lambda e: e["cause"] == "client"),
        excess_engine=total(out, "excess", lambda e: e["cause"] == "engine"),
        side_computed=total(out, "computed", lambda e: e["side"]),
        rough=total(out, "rough"),
        ttft=round(total(out, "ttft"), 1),
        ttft_per_req=round(total(out, "ttft") / n, 2),
        over5=round(100 * sum(e["ttft"] > 5 for e in out) / n),
        ratio=round(ratio, 3),
    )


def load(d):
    rows = [r for r in log_rows(d + "/server.log") if r["label"] != "idle"]
    files = sorted(glob.glob(d + "/dump/*.json"))
    assert len(rows) == len(files), (d, len(rows), len(files))
    return rows, [body_info(json.load(open(f))) for f in files]


if __name__ == "__main__":
    detail = "--detail" in sys.argv
    cols = [
        "n",
        "side",
        "computed",
        "sent",
        "new",
        "excess",
        "excess_client",
        "excess_engine",
        "side_computed",
        "rough",
        "ttft",
        "ttft_per_req",
        "over5",
        "ratio",
    ]
    print("run".ljust(22), *[c.rjust(9) for c in cols])
    for d in [a for a in sys.argv[1:] if not a.startswith("--")]:
        out, ratio = analyse(*load(d))
        s = summary(out, ratio)
        print("/".join(d.rstrip("/").split("/")[-2:]).ljust(22), *[str(s[c]).rjust(9) for c in cols])
        if detail:
            for e in out:
                if e["excess"] > 1000:
                    print(
                        f"   req {e['i']:2d} {e['t']} prompt {e['prompt']:6d} reused {e['reused']:6d} "
                        f"computed {e['computed']:6d} new~{e['new']:6d} excess {e['excess']:6d} "
                        f"cause={e['cause']} ttft={e['ttft']:.1f}"
                    )
