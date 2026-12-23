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
import os
import re
import sys
import time
from collections import Counter

import lookback_pairing as pairing

REQ = re.compile(
    r"^(\d\d):(\d\d):(\d\d) Request(?: \[([^\]]*)\])?: (\d+) prompt tokens"
    r"(?: \((\d+) reused, (\d+) computed in ([\d.]+) (m?s).*?\), (\d+) tokens in ([\d.]+) s)?"
)
REFUSED = re.compile(r"^(\d\d):(\d\d):(\d\d) Request(?: \[([^\]]*)\])?: refused, (\d+) prompt tokens")


def seconds_of_day(m):
    return int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])


def log_rows(path, with_refused=False):
    """Request rows of the server log; refused requests (HTTP 400) too when asked, marked refused=True."""
    rows = []
    with open(path, errors="replace") as f:
        lines = f.read().splitlines()
    for line in lines:
        m = REQ.match(line)
        if m:
            p = int(m[5])
            s = float(m[8] or 0) / (1000 if m[9] == "ms" else 1)
            rows.append(
                dict(
                    t=line[:8],
                    end_s=seconds_of_day(m),
                    label=m[4] or "",
                    prompt=p,
                    reused=int(m[6] or 0),
                    computed=int(m[7] or p),
                    ttft=s,
                    gen=int(m[10] or 0),
                    gen_s=float(m[11] or 0),
                    refused=False,
                )
            )
            continue
        m = REFUSED.match(line) if with_refused else None
        if m:
            p = int(m[5])
            rows.append(
                dict(
                    t=line[:8],
                    end_s=seconds_of_day(m),
                    label=m[4] or "",
                    prompt=p,
                    reused=0,
                    computed=0,
                    ttft=0.0,
                    gen=0,
                    gen_s=0.0,
                    refused=True,
                )
            )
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
    return sum(e.get(key, 0) for e in out if keep(e))


def summary(out, ratio, refused=0):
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
        refused=refused,
        summaries=sum(1 for e in out if e.get("summary")),
        summary_gen=total(out, "gen", lambda e: e.get("summary")),
        summary_gen_s=round(total(out, "gen_s", lambda e: e.get("summary"))),
        busy_s=round(total(out, "ttft") + total(out, "gen_s")),
    )


SUMMARY_MARKS = ("Respond with TEXT ONLY. Do NOT call any tools", "context summarization assistant")


def is_summary(body):
    """The client's own compaction: a text-only summary in the last message (Claude Code) or a summarizer (pi)."""
    last = json.dumps(body["messages"][-1]) if body.get("messages") else ""
    return any(m in last or m in json.dumps(body.get("system", "")) for m in SUMMARY_MARKS)


def dump_info(path):
    with open(path) as f:
        body = json.load(f)
    chars = len(json.dumps(body.get("system", "")) + json.dumps(body.get("tools", "")) + json.dumps(body["messages"]))
    t = os.stat(path).st_mtime
    lt = time.localtime(t)
    arrival = lt.tm_hour * 3600 + lt.tm_min * 60 + lt.tm_sec + t % 1
    return dict(arrival_s=arrival, chars=chars, info=body_info(body), summary=is_summary(body))


def start_of(r):
    return r["end_s"] - r["ttft"] - r["gen_s"]


def refusals(rows, d):
    """Requests of the run that were refused: their log rows, or, in an older log without them, the POST statuses."""
    refused = [r for r in rows if r["refused"]]
    if refused:
        return len(refused), True
    return sum(1 for st in pairing.post_statuses(d + "/server.log") if st != 200), False


def load(d):
    """(rows, bodies, refused) of a run directory; refused requests are left out of rows and bodies."""
    rows = [r for r in log_rows(d + "/server.log", with_refused=True) if "idle" not in r["label"].split(", ")]
    dumps = [dump_info(f) for f in sorted(glob.glob(d + "/dump/*.json"))]
    n_refused, has_rows = refusals(rows, d)
    if not n_refused and len(rows) == len(dumps):
        pair = list(range(len(rows)))
    else:
        rows.sort(key=lambda r: r["end_s"] if r["refused"] else start_of(r))
        pair = pairing.pair(rows, dumps, 0 if has_rows else n_refused, check=has_rows)
    kept = [(r, dumps[i]) for r, i in zip(rows, pair, strict=True) if not r["refused"]]
    for r, x in kept:
        r["summary"] = x["summary"]
    return [r for r, _ in kept], [x["info"] for _, x in kept], n_refused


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
        "refused",
        "summaries",
        "summary_gen",
        "summary_gen_s",
        "busy_s",
    ]
    print("run".ljust(22), *[c.rjust(9) for c in cols])
    for d in [a for a in sys.argv[1:] if not a.startswith("--")]:
        rows, bodies, refused = load(d)
        out, ratio = analyse(rows, bodies)
        s = summary(out, ratio, refused)
        print("/".join(d.rstrip("/").split("/")[-2:]).ljust(22), *[str(s[c]).rjust(9) for c in cols])
        if detail:
            for e in out:
                if e["excess"] > 1000:
                    print(
                        f"   req {e['i']:2d} {e['t']} prompt {e['prompt']:6d} reused {e['reused']:6d} "
                        f"computed {e['computed']:6d} new~{e['new']:6d} excess {e['excess']:6d} "
                        f"cause={e['cause']} ttft={e['ttft']:.1f}"
                    )
