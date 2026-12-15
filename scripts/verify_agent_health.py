#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""E2E agent-health verifier for tona-server: prefix-cache parity, anti-loop, and tool-call anti-stall."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

STALL_PATTERNS = (
    re.compile(
        r"\b(?:i will now|i'll now|i am going to|i'm going to)\s+(?:edit|read|run|update|check|inspect|open|fix)"
    ),
    re.compile(r"\b(?:let me|let's)\s+(?:edit|read|run|update|check|inspect|open|fix|modify|call)\b"),
    re.compile(r"\b(?:next,\s*i(?:'ll| will)|now\s+i(?:'ll| will))\s+(?:edit|read|run|update|check|inspect|call)\b"),
    re.compile(r"\bgoing to (?:edit|read|run|update|check|inspect|call)\b"),
)


def _tool(name: str, desc: str, props: dict[str, dict[str, str]], req: list[str]) -> dict:
    params = {"type": "object", "properties": props, **({"required": req} if req else {})}
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}


OPENAI_TOOLS = [
    _tool("read_file", "Read a source file.", {"path": {"type": "string"}}, ["path"]),
    _tool(
        "edit_file",
        "Replace text in a file.",
        {"path": {"type": "string"}, "target": {"type": "string"}, "replacement": {"type": "string"}},
        ["path", "target", "replacement"],
    ),
    _tool("run_tests", "Run the test suite.", {"pattern": {"type": "string"}}, []),
]
ANTHROPIC_TOOLS = [
    {
        "name": t["function"]["name"],
        "description": t["function"]["description"],
        "input_schema": t["function"]["parameters"],
    }
    for t in OPENAI_TOOLS
]


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text)


def find_ngram_loop(text: str, n: int = 16, min_repeats: int = 4) -> tuple[str, int] | None:
    toks = tokenize_words(text)
    if len(toks) < n * min_repeats:
        return None
    counts: Counter[tuple[str, ...]] = Counter()
    for i in range(len(toks) - n + 1):
        gram = tuple(toks[i : i + n])
        if len(set(gram)) < 3:
            continue
        counts[gram] += 1
        if counts[gram] >= min_repeats:
            return " ".join(gram), counts[gram]
    return None


def is_premature_stall(text: str, finish_reason: str, tool_call_count: int) -> str | None:
    if tool_call_count > 0 or finish_reason not in ("stop", "end_turn"):
        return None
    tail = text.strip()[-400:].lower()
    for pat in STALL_PATTERNS:
        if m := pat.search(tail):
            return m.group(0)
    return None


def check_non_empty_long(text: str, min_chars: int = 80, n: int = 16, min_repeats: int = 4) -> str | None:
    cleaned = text.strip()
    if len(cleaned) < min_chars:
        return f"output too short ({len(cleaned)} chars < {min_chars})"
    if loop := find_ngram_loop(cleaned, n=n, min_repeats=min_repeats):
        return f"{n}-gram repeated {loop[1]}x: {loop[0]!r}"
    return None


def _origin(url: str) -> tuple[str, str, int | None]:
    p = urllib.parse.urlsplit(url)
    scheme = p.scheme.lower()
    port = p.port if p.port is not None else (443 if scheme == "https" else 80 if scheme == "http" else None)
    return scheme, (p.hostname or "").lower(), port


class _SameOriginAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuses HTTPS downgrades and strips Authorization/Cookie/x-api-key on cross-origin redirects."""

    def redirect_request(self, req, *args):  # args: fp, code, msg, headers, newurl
        fp, code, msg, headers, newurl = args
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        old_origin, new_origin = _origin(req.full_url), _origin(resolved)
        if new_origin[0] not in ("http", "https") or (old_origin[0] == "https" and new_origin[0] != "https"):
            raise urllib.error.HTTPError(resolved, code, f"refused redirect to {new_origin[0]}", headers, fp)
        new_req = super().redirect_request(req, fp, code, msg, headers, resolved)
        if new_req is not None and old_origin != new_origin:
            for hdrs in (new_req.headers, new_req.unredirected_hdrs):
                for key in [k for k in hdrs if k.lower() in ("authorization", "cookie", "x-api-key")]:
                    del hdrs[key]
        return new_req


def _open_url(req: urllib.request.Request | str, timeout: float):
    return urllib.request.build_opener(_SameOriginAuthRedirectHandler()).open(req, timeout=timeout)


def post_json(url: str, payload: dict, api_key: str = "", timeout: float = 240.0) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"], headers["x-api-key"] = f"Bearer {api_key}", api_key
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with _open_url(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def anthropic_text(resp: dict) -> str:
    return "\n".join(
        f"<think>{b.get('thinking', '')}</think>" if b.get("type") == "thinking" else b.get("text", "")
        for b in resp.get("content", [])
        if b.get("type") in ("thinking", "text")
    )


def anthropic_plain_text(resp: dict) -> str:
    return "".join(b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text")


def openai_text(resp: dict) -> tuple[str, str, list[dict]]:
    ch = resp["choices"][0]
    msg = ch["message"]
    content, reasoning = msg.get("content") or "", msg.get("reasoning_content") or ""
    combined = (reasoning + "\n" + content).strip() if reasoning else content
    return combined, ch.get("finish_reason") or "", msg.get("tool_calls") or []


def run_cached_turns(url: str, api_key: str, timeout: float) -> tuple[list[dict], str, list[str]]:
    base = url.rstrip("/") + "/v1/messages"
    turns = (
        "Remember these three facts: code=AX9, port=7421, mode=strict. Reply with OK and repeat them.",
        "What is the port number from earlier? Reply in one short sentence.",
        "List the code, port, and mode as a single JSON object with keys code, port, mode.",
    )
    msgs, reused, last_cached = [], [], ""
    for i, prompt in enumerate(turns):
        msgs.append({"role": "user", "content": prompt})
        body = {"model": "default", "messages": msgs, "max_tokens": 64 if i == 2 else 48, "temperature": 0.0}
        resp = post_json(base, body, api_key, timeout)
        reused.append(int(resp.get("usage", {}).get("cache_read_input_tokens", 0)))
        last_cached = anthropic_text(resp)
        msgs.append({"role": "assistant", "content": anthropic_plain_text(resp) or "OK"})
    errs = [f"cache_parity: expected cache hits on turns 2&3, got {reused}"] if reused[1] <= 0 or reused[2] <= 0 else []
    return msgs[:-1], last_cached, errs


def verify_fresh_turn3(url: str, msgs: list[dict], expected: str, api_key: str, timeout: float) -> list[str]:
    resp = post_json(
        url.rstrip("/") + "/v1/messages",
        {"model": "default", "messages": msgs, "max_tokens": 64, "temperature": 0.0},
        api_key,
        timeout,
    )
    errs: list[str] = []
    if (reused := int(resp.get("usage", {}).get("cache_read_input_tokens", 0))) != 0:
        errs.append(f"cache_parity: fresh server reused {reused} cached tokens (expected 0)")
    actual = anthropic_text(resp)
    if actual != expected:
        h_e, h_a = hashlib.sha256(expected.encode()).hexdigest()[:12], hashlib.sha256(actual.encode()).hexdigest()[:12]
        errs.append(f"cache_parity: cached vs fresh mismatch ({h_e} != {h_a})")
    return errs


def check_long_generation(url: str, api_key: str, max_tokens: int, timeout: float) -> list[str]:
    prompt = (
        "Write a detailed technical explanation of how a ring-buffered KV cache and paged memory allocator work "
        "together during multi-turn LLM inference. Include concrete pseudocode for eviction."
    )
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    resp = post_json(url.rstrip("/") + "/v1/chat/completions", body, api_key, timeout)
    problem = check_non_empty_long(openai_text(resp)[0])
    return [f"long_gen: {problem}"] if problem else []


def check_tool_antistall(url: str, api_key: str, timeout: float) -> list[str]:
    errs: list[str] = []
    task = "Inspect src/math_utils.py with read_file, fix the bug in clamp_ratio with edit_file, then call run_tests."
    msgs: list[dict] = [{"role": "user", "content": task}]
    oai = url.rstrip("/") + "/v1/chat/completions"
    r1 = post_json(
        oai,
        {"model": "default", "messages": msgs, "tools": OPENAI_TOOLS, "max_tokens": 256, "temperature": 0.0},
        api_key,
        timeout,
    )
    txt1, fin1, calls1 = openai_text(r1)
    if stall1 := is_premature_stall(txt1, fin1, len(calls1)):
        errs.append(f"tool_antistall(openai turn 1): premature stall ({stall1!r}, finish_reason={fin1})")
    elif calls1:
        msgs.append(r1["choices"][0]["message"])
        for c in calls1:
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": c["id"],
                    "content": "def clamp_ratio(x: float) -> float:\n    return min(max(x, 0.0), 0.99)\n",
                }
            )
        r2 = post_json(
            oai,
            {"model": "default", "messages": msgs, "tools": OPENAI_TOOLS, "max_tokens": 256, "temperature": 0.0},
            api_key,
            timeout,
        )
        txt2, fin2, calls2 = openai_text(r2)
        if stall2 := is_premature_stall(txt2, fin2, len(calls2)):
            errs.append(f"tool_antistall(openai turn 2): premature stall ({stall2!r}, finish_reason={fin2})")
    ar = post_json(
        url.rstrip("/") + "/v1/messages",
        {
            "model": "default",
            "messages": [{"role": "user", "content": task}],
            "tools": ANTHROPIC_TOOLS,
            "max_tokens": 256,
            "temperature": 0.0,
        },
        api_key,
        timeout,
    )
    uses = [b for b in ar.get("content", []) if b.get("type") == "tool_use"]
    if stall_a := is_premature_stall(anthropic_plain_text(ar), ar.get("stop_reason") or "", len(uses)):
        errs.append(f"tool_antistall(anthropic): premature stall ({stall_a!r}, stop_reason={ar.get('stop_reason')})")
    return errs


def spawn_tona_server(args: argparse.Namespace, extra_env: dict[str, str]) -> tuple[subprocess.Popen[str], str]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [args.spawn_server, args.model, "--port", str(port), "--ctx", str(args.ctx)]
    for flag, val in (("--mtp", args.mtp), ("--dflash", args.dflash)):
        if val:
            cmd += [flag, val]
    proc = subprocess.Popen(
        cmd,
        env={**os.environ, "TONA_DETERMINISTIC": "1", **extra_env},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    url, deadline = f"http://127.0.0.1:{port}", time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"tona-server exited {proc.returncode}:\n{proc.stdout.read() if proc.stdout else ''}")
        try:
            with _open_url(f"{url}/status", timeout=2.0) as r:
                if json.loads(r.read().decode("utf-8")).get("ready"):
                    return proc, url
        except Exception:
            time.sleep(0.3)
    proc.terminate()
    raise RuntimeError("tona-server timed out waiting for /status ready")


def stop_server(proc: subprocess.Popen[str] | None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def run_spawned(args: argparse.Namespace) -> list[str]:
    errs: list[str] = []
    p1, url1 = spawn_tona_server(args, {})
    try:
        for name, fn in (
            ("long_gen", lambda: check_long_generation(url1, args.api_key, args.long_tokens, args.timeout)),
            ("tool_antistall", lambda: check_tool_antistall(url1, args.api_key, args.timeout)),
        ):
            e = fn()
            print(f"  [{name}] {'PASS' if not e else 'FAIL: ' + '; '.join(e)}")
            errs.extend(e)
        msgs_t3, cached_out, c_errs = run_cached_turns(url1, args.api_key, args.timeout)
    finally:
        stop_server(p1)
    p2, url2 = spawn_tona_server(args, {"TONA_PROMPT_RAM_GB": "0"})
    try:
        cp_errs = c_errs + verify_fresh_turn3(url2, msgs_t3, cached_out, args.api_key, args.timeout)
    finally:
        stop_server(p2)
    print(f"  [cache_parity] {'PASS' if not cp_errs else 'FAIL: ' + '; '.join(cp_errs)}")
    return errs + cp_errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    for f, h in (
        ("--url", "Running tona-server base URL"),
        ("--fresh-url", "Optional cache-free server URL"),
        ("--spawn-server", "Path to tona-server binary"),
        ("--model", "Model GGUF path"),
        ("--mtp", "Optional MTP GGUF path"),
        ("--dflash", "Optional DFlash/DSpark GGUF path"),
    ):
        ap.add_argument(f, help=h)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--long-tokens", type=int, default=512)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--timeout", type=float, default=240.0)
    args = ap.parse_args(argv)
    if args.spawn_server:
        if not args.model:
            ap.error("--model is required with --spawn-server")
        return 1 if run_spawned(args) else 0
    if not args.url:
        ap.error("provide either --url or --spawn-server")
    msgs_t3, cached_out, c_errs = run_cached_turns(args.url, args.api_key, args.timeout)
    if args.fresh_url:
        c_errs += verify_fresh_turn3(args.fresh_url, msgs_t3, cached_out, args.api_key, args.timeout)
    checks = (
        ("cache_parity", c_errs),
        ("long_gen", check_long_generation(args.url, args.api_key, args.long_tokens, args.timeout)),
        ("tool_antistall", check_tool_antistall(args.url, args.api_key, args.timeout)),
    )
    for name, e in checks:
        print(f"  [{name}] {'PASS' if not e else 'FAIL: ' + '; '.join(e)}")
    return 1 if any(e for _, e in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
