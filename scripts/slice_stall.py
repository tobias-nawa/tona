#!/usr/bin/python3 -I
"""Stall of a decoding conversation while another conversation prefills a long prompt (issue #175).

scripts/slice_stall.py PORT [--rounds N] [--long-chars C] [--salt S] [--out FILE.jsonl]

Per round: conversation A decodes a long story (streaming; it must still run when B is done, the row says a_alive);
once it has produced 20 tokens, conversation B sends a long prompt (a salt first, so no cache serves it) and gets a
16-token greedy answer (its hash is the identity check). A new short request C is sent 2 s
after B. One JSON line per round: B's prefill time (its time to first token), the gaps between A's tokens while B
prefills (max, p95, mean), A's tokens in that window, and C's time to first token (it is admitted only after B's
prefill, so slicing does not change it; the number shows that). Needs a server with TONA_SEQS >= 3.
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
    """One streaming request; rec[key] gets the monotonic time of every content delta and rec[key + '_end']."""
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


def one_round(port: int, chars: int, salt: str) -> dict:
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
    time.sleep(2)
    c = threading.Thread(target=stream, args=(port, "Say hi.", 1, rec, "c"))
    c.start()
    b.join()
    c.join()
    a.join()
    alive = bool(rec.get("a")) and rec["a"][-1] > (
        rec["b"][0] if rec.get("b") else rec["b_end"]
    )  # A still decoded when B was done
    t_first = rec["b"][0] if rec.get("b") else rec["b_end"]
    inside = [t for t in rec["a"] if t_b <= t <= t_first]
    starts = [t_b, *inside]
    gaps = [
        y - x for x, y in zip([t_b, *inside], [*inside, t_first], strict=True)
    ]  # the first and last gap include the edges
    return {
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
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--long-chars", type=int, default=120000)
    ap.add_argument("--salt", default="s0", help="same salt, same prompts: arms compare the hash of B's answer")
    ap.add_argument("--out")
    a = ap.parse_args()
    for i in range(a.rounds):
        row = {"round": i, **one_round(a.port, a.long_chars, f"{a.salt}-{i}")}
        print(json.dumps(row), flush=True)
        if a.out:
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
