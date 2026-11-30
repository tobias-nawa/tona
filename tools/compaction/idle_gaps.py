#!/usr/bin/env python3
"""Idle time in a recorded session: how many seconds lie in pauses of at least T seconds between two requests.

A pause starts when the model finished an answer (last assistant event) and ends at the next event that triggers a
request: a tool result (the agent ran a tool) or a user message (the user answered). Prints, per threshold, the
number of pauses, the idle seconds above the threshold and the share of the session's wall time.

    idle_gaps.py MESSAGES.json [--max-pause-s 14400]
"""

import argparse
import itertools
import json
from datetime import datetime

THRESHOLDS = (1, 2, 3, 5, 10, 30, 60, 300)


def stamp(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def pauses(msgs, max_pause):
    out = []
    for prev, cur in itertools.pairwise(msgs):
        if prev["role"] != "assistant" or cur["role"] == "assistant":
            continue
        gap = stamp(cur["ts"]) - stamp(prev.get("ts_end", prev["ts"]))
        if 0 <= gap <= max_pause:
            out.append((cur["role"], gap))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("messages")
    ap.add_argument("--max-pause-s", type=float, default=14400, help="longer pauses are breaks, not counted")
    a = ap.parse_args()
    with open(a.messages, encoding="utf-8") as fh:
        msgs = json.load(fh)
    ps = pauses(msgs, a.max_pause_s)
    wall = stamp(msgs[-1]["ts"]) - stamp(msgs[0]["ts"])
    total = sum(g for _, g in ps)
    print(f"{len(msgs)} messages, wall {wall / 3600:.1f} h, counted pauses {len(ps)}, {total / 3600:.1f} h")
    for role in ("tool", "user"):
        print(f"pauses before a {role} event: {sum(1 for r, _ in ps if r == role)}")
    for t in THRESHOLDS:
        sel = [g for _, g in ps if g >= t]
        print(f"T={t:>4}s: {len(sel):>6} pauses, {sum(g - t for g in sel) / 3600:7.1f} h usable after the threshold")
    for lo, hi in ((0, 3), (3, 10), (10, 60), (60, 600), (600, 1e9)):
        sel = [g for _, g in ps if lo <= g < hi]
        print(f"gap {lo}-{hi}s: {len(sel)}")


if __name__ == "__main__":
    main()
