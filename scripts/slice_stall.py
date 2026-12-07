#!/usr/bin/python3 -I
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Stall and admission latency under concurrent long prefill (issues #175, #184).

scripts/slice_stall.py PORT [--rounds N] [--long-chars C] [--salt S] [--solo] [--out FILE.jsonl]

Concurrent mode (default, needs TONA_SEQS >= 3):
  Conversation A decodes a long story (streaming; a_alive checks it still runs when B finishes).
  Once A emits 20 tokens, B sends a cold salted long prompt and decodes 16 greedy tokens (b_text_sha).
  Short request C ("Say hi.", 1 token) is sent 2 s after B.
  Reports B prefill time, A inter-token gaps during B (max, p95, mean), A tokens in window, and C TTFT.

Solo mode (--solo):
  Sends only B (cold salted long prompt, 16 greedy tokens) to measure single-client prefill throughput.
"""

import argparse
import hashlib
import http.client
import json
import os
import statistics
import threading
import time
import uuid

HEADERS = {"content-type": "application/json", "x-api-key": "x", "anthropic-version": "2023-06-01"}
LONG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench-long-code.txt")


def stream(port: int, prompt: str, max_tokens: int, rec: dict, key: str, watch: tuple | None = None):
    """One streaming request; rec[key] stores monotonic times of content deltas and rec[key + '_end']."""
    body = {
        "model": "x",
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
    }
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    rec[key + "_sent"] = time.monotonic()
    c.request("POST", "/v1/messages", json.dumps(body), HEADERS)
    r = c.getresponse()
    times = rec.setdefault(key, [])
    for line in r:
        if line.startswith(b"data:") and b"message_start" in line:
            rec[key + "_in"] = json.loads(line[5:]).get("message", {}).get("usage", {}).get("input_tokens")
        if line.startswith(b"data:") and b"content_block_delta" in line:
            times.append(time.monotonic())
            rec.setdefault(key + "_text", []).append(json.loads(line[5:]).get("delta", {}).get("text", ""))
            if watch is not None and len(times) >= watch[1]:
                watch[0].set()
    rec[key + "_end"] = time.monotonic()
    c.close()


def long_prompt(chars: int, salt: str) -> str:
    with open(LONG, encoding="utf-8") as f:
        text = f.read()
    body = (text * (chars // len(text) + 1))[:chars]
    return f"[{salt}]\n{body}\nAnswer with the number of the first line only."


def percentile(v: list, p: float) -> float:
    s = sorted(v)
    return s[min(len(s) - 1, int(p * len(s)))]


def one_solo_round(port: int, chars: int, salt: str) -> dict:
    rec: dict = {}
    t_b = time.monotonic()
    stream(port, long_prompt(chars, salt), 16, rec, "b")
    t_first = rec["b"][0] if rec.get("b") else rec["b_end"]
    b_in = rec.get("b_in") or 0
    dt = t_first - t_b
    return {
        "mode": "solo",
        "b_in_tokens": b_in,
        "b_prefill_s": round(dt, 3),
        "b_prefill_tok_s": round(b_in / max(dt, 1e-9), 1),
        "b_text_sha": hashlib.sha256("".join(rec.get("b_text", [])).encode()).hexdigest()[:16],
    }


def one_round(port: int, chars: int, salt: str, c_delay: float) -> dict:
    rec: dict = {}
    warm = threading.Event()
    a = threading.Thread(
        target=stream,
        args=(
            port,
            f"[{uuid.uuid4()}] Tell me a very long story about a lighthouse keeper, at least 4000 words, no headings.",
            3000,
            rec,
            "a",
            (warm, 20),
        ),
    )
    a.start()
    warm.wait(120)
    b = threading.Thread(target=stream, args=(port, long_prompt(chars, salt), 16, rec, "b"))
    t_b = time.monotonic()
    b.start()
    time.sleep(c_delay)
    c = threading.Thread(target=stream, args=(port, "Say hi.", 1, rec, "c"))
    c.start()
    b.join()
    c.join()
    a.join()
    alive = bool(rec.get("a")) and rec["a"][-1] > (rec["b"][0] if rec.get("b") else rec["b_end"])
    t_first = rec["b"][0] if rec.get("b") else rec["b_end"]
    inside = [t for t in rec["a"] if t_b <= t <= t_first]
    starts = [t_b, *inside]
    gaps = [y - x for x, y in zip([t_b, *inside], [*inside, t_first], strict=True)]
    return {
        "mode": "concurrent",
        "a_alive": alive,
        "a_tokens_total": len(rec.get("a", [])),
        "b_in_tokens": rec.get("b_in"),
        "b_prefill_s": round(t_first - t_b, 3),
        "b_text_sha": hashlib.sha256("".join(rec.get("b_text", [])).encode()).hexdigest()[:16],
        "a_tokens_in_window": len(inside),
        "a_gap_max_s": round(max(gaps), 3),
        "a_gaps_top": [
            [round(x - t_b, 2), round(g, 2)] for x, g in sorted(zip(starts, gaps, strict=True), key=lambda p: -p[1])[:4]
        ],
        "a_gap_p95_s": round(percentile(gaps, 0.95), 3),
        "a_gap_mean_s": round(statistics.fmean(gaps), 3),
        "c_ttft_s": round(rec["c"][0] - rec["c_sent"], 3) if rec.get("c") else None,
        "c_text_sha": hashlib.sha256("".join(rec.get("c_text", [])).encode()).hexdigest()[:16],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--long-chars", type=int, default=48000)
    ap.add_argument("--c-delay", type=float, default=1.0)
    ap.add_argument("--salt", default="s0", help="same salt, same prompts: arms compare the hash of B's answer")
    ap.add_argument("--solo", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    for i in range(a.rounds):
        row_data = (
            one_solo_round(a.port, a.long_chars, f"{a.salt}-{i}")
            if a.solo
            else one_round(a.port, a.long_chars, f"{a.salt}-{i}", a.c_delay)
        )
        row = {"round": i, **row_data}
        print(json.dumps(row), flush=True)
        if a.out:
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
