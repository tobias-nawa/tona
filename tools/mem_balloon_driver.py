# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Chat driver for the balloon runs (tools/mem_balloon.py): the same greedy request in a loop against a running
server, one log line per request. Passes when no request fails and every answer equals the first one; the speed per
request and the free RAM at its end show how the server held up while the balloon was up and after it.

Usage: python3 tools/mem_balloon_driver.py LOG --port N [--duration-s 2400] [--max-tokens 128]

The decode rate here is tokens per second of the whole request (a short prompt, so prefill is a small part): compare
the same driver without the balloon, never against another tool's decode rate.
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.request

PROMPT = "Write a Python function that merges two sorted lists into one sorted list, with a short docstring."


def mem_available_gb() -> float:
    if sys.platform == "darwin":
        return float("nan")
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    return float("nan")


def ask(port: int, max_tokens: int, timeout_s: float) -> tuple[str, int]:
    body = json.dumps(
        {
            "model": "tona",
            "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        data = json.load(r)
    return data["choices"][0]["message"]["content"], int(data["usage"]["completion_tokens"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--duration-s", type=float, default=2400)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--timeout-s", type=float, default=300)
    args = ap.parse_args()
    ref, failed, differ, n = "", 0, 0, 0
    t0 = time.time()
    with open(args.log, "a", buffering=1) as log:
        while time.time() - t0 < args.duration_s:
            t = time.time()
            try:
                text, toks = ask(args.port, args.max_tokens, args.timeout_s)
            except Exception as e:  # any failure of a request is a finding
                failed += 1
                log.write(f"{time.time() - t0:8.1f} s  FAILED {type(e).__name__}: {e}\n")
                time.sleep(2)
                continue
            dt = time.time() - t
            h = hashlib.sha256(text.encode()).hexdigest()[:12]
            ref = ref or h
            differ += h != ref
            n += 1
            log.write(
                f"{time.time() - t0:8.1f} s  request {n:4d}  {toks:4d} tokens  {toks / dt:6.2f} tok/s  "
                f"answer {h} {'same' if h == ref else 'DIFFERENT'}  available {mem_available_gb():5.1f} GB\n"
            )
        log.write(f"END: {n} requests, {failed} failed, {differ} different\n")
    return 0 if n > 0 and failed == 0 and differ == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
