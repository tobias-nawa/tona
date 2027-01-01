#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Helpers of scripts/cuda-kv-split-check.sh, the KV cache session on a rented NVIDIA card.

  probe    start tona-server on a model with a wanted context, wait until it is ready, record what the engine planned
           (context, KV format, bytes, where, cells in VRAM, resident size) as JSON, stop the server
  compare  `tona setup --dry-run --json` against those probe files: the card, the budget and the context agree
  abort    a client disconnects 5 s into a prompt of about 60,000 tokens; seconds until the next request is answered
  summary  steps.tsv of the session as one table (planned and measured minutes, disk, result) and the last 30 log
           lines of every failed step

Standard library only. The server runs on a free port other than 8662, 8667, 8668 and 8080 and is stopped by its pid.
"""

import argparse
import contextlib
import http.client
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

FORBIDDEN_PORTS = {8662, 8667, 8668, 8080}
LOADED = re.compile(
    r"loaded (?P<id>\S+) in (?P<secs>[0-9.]+) s: context (?P<context>\d+) \(KV ?(?P<format>\S*) "
    r"(?P<kv_gb>[0-9.]+) GB in (?P<where>RAM|VRAM)\), VRAM (?P<vram_gb>[0-9.]+) GB, "
    r"(?P<slots>\d+) expert slots per layer, (?P<pinned_gb>[0-9.]+) GB pinned"
)
SPLIT = re.compile(
    r"KV cache \((?P<format>\w+) rows\): (?P<hot>\d+) of (?P<cells>\d+) cells of every attention layer in VRAM .*"
    r"rest in pinned RAM \((?P<cold_gb>[0-9.]+) GB\)(?P<cut>, the context is cut)?"
)


def parse_log(text: str) -> dict:
    """The numbers of the 'loaded' line and of the split line of a server log; missing parts are left out."""
    found: dict = {}
    if m := LOADED.search(text):
        found.update(
            context=int(m["context"]),
            kv_format=m["format"],
            kv_gb=float(m["kv_gb"]),
            kv_where=m["where"],
            vram_gb=float(m["vram_gb"]),
            expert_slots=int(m["slots"]),
            pinned_gb=float(m["pinned_gb"]),
            load_s=float(m["secs"]),
        )
    if m := SPLIT.search(text):
        found.update(
            split_hot_cells=int(m["hot"]),
            split_cells=int(m["cells"]),
            split_cold_gb=float(m["cold_gb"]),
            split_cut=bool(m["cut"]),
        )
    return found


def rss_gb(pid: int) -> float:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1e6
    return 0.0


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read())


def stop(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def wait_ready(proc: subprocess.Popen, base: str, timeout: int) -> str:
    """Empty when the server answers ready, else the reason it did not."""
    deadline = time.time() + timeout
    while time.time() < deadline and proc.poll() is None:
        with contextlib.suppress(OSError):
            if get_json(base + "/status").get("ready"):
                return ""
        time.sleep(2)
    return "server exited" if proc.poll() is not None else "not ready in time"


def cmd_probe(a: argparse.Namespace) -> int:
    if a.port in FORBIDDEN_PORTS:
        print(f"port {a.port} belongs to a running service", file=sys.stderr)
        return 2
    env = dict(os.environ, TONA_DETERMINISTIC="1")
    for item in a.env:
        key, _, value = item.partition("=")
        env[key] = value
    log = Path(a.out).with_suffix(".log")
    cmd = [a.server, a.model, "--port", str(a.port), "--ctx", str(a.ctx)]
    with open(log, "w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    result: dict = {"tag": a.tag, "model": a.name, "asked_context": a.ctx, "env": a.env}
    try:
        base = f"http://127.0.0.1:{a.port}"
        if error := wait_ready(proc, base, a.timeout):
            result["error"] = error
        else:
            meta = get_json(base + "/v1/models")["data"][0]["meta"]
            result.update(n_ctx=meta.get("n_ctx"), kv_fast_ctx=meta.get("kv_fast_ctx"), rss_gb=rss_gb(proc.pid))
    finally:
        stop(proc)
    result.update(parse_log(log.read_text()))
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))
    return 1 if "error" in result or "context" not in result else 0


def post_json(port: int, path: str, body: dict, timeout: float = 900) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = conn.getresponse()
    data = r.read()
    conn.close()
    return r.status, json.loads(data) if data else {}


def prompt_of_tokens(port: int, corpus: Path, want: int) -> tuple[str, int]:
    """Text from the corpus that the server counts as about `want` tokens (count_tokens, two rounds of scaling)."""
    raw = corpus.read_text(errors="replace")
    chars = want * 3
    for _ in range(3):
        text = raw[:chars]
        body = {"model": "m", "messages": [{"role": "user", "content": text}]}
        _, r = post_json(port, "/v1/messages/count_tokens", body)
        n = int(r["input_tokens"])
        if abs(n - want) <= want // 30:
            break
        chars = int(chars * want / n)
    return text, n


def start_server(a: argparse.Namespace, log: Path) -> subprocess.Popen:
    env = dict(os.environ, TONA_DETERMINISTIC="1")
    for item in a.env:
        key, _, value = item.partition("=")
        env[key] = value
    with open(log, "w") as lf:
        cmd = [a.server, a.model, "--port", str(a.port), "--ctx", str(a.ctx)]
        return subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)


def small_request(port: int) -> float:
    t0 = time.time()
    body = {"model": "m", "messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 4}
    status, _ = post_json(port, "/v1/chat/completions", body)
    if status != 200:
        raise RuntimeError(f"the next request answered {status}")
    return time.time() - t0


def cmd_abort(a: argparse.Namespace) -> int:
    if a.port in FORBIDDEN_PORTS:
        print(f"port {a.port} belongs to a running service", file=sys.stderr)
        return 2
    proc = start_server(a, Path(a.out).with_suffix(".log"))
    result: dict = {"tag": a.tag, "model": a.name, "disconnect_after_s": a.after}
    try:
        if error := wait_ready(proc, f"http://127.0.0.1:{a.port}", a.timeout):
            result["error"] = error
        else:
            text, n = prompt_of_tokens(a.port, Path(a.corpus), a.tokens)
            result["prompt_tokens"] = n
            result["steady_request_s"] = round(small_request(a.port), 2)
            conn = http.client.HTTPConnection("127.0.0.1", a.port, timeout=60)
            body = {"model": "m", "stream": True, "max_tokens": 16, "messages": [{"role": "user", "content": text}]}
            conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            time.sleep(a.after)
            conn.sock.close()  # the client is gone while the prompt is still being processed
            result["next_request_s"] = round(small_request(a.port), 2)
            result["steady_request_s_after"] = round(small_request(a.port), 2)
    except (OSError, RuntimeError, KeyError, ValueError) as e:
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        stop(proc)
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))
    return 1 if "error" in result else 0


def setup_models(setup: dict) -> dict:
    """model id -> context_tokens of the settings that tona setup would start it with"""
    out = {}
    for m in setup.get("models", []):
        if not isinstance(m, dict):
            continue
        speed = m.get("speed")
        settings = (speed.get("settings") if isinstance(speed, dict) else None) or {}
        if "context_tokens" in settings:
            out[m["id"]] = int(settings["context_tokens"])
    return out


def compare(setup: dict, probes: list[dict]) -> list[str]:
    """Findings where the plan of tona setup and the log of the engine disagree; empty means they agree."""
    finds = []
    backend = str(setup.get("hardware", {}).get("backend", ""))
    if not backend.startswith("cuda"):
        finds.append(f"setup names backend {backend!r}, not a CUDA one")
    finds += [f"setup error note: {n['text']}" for n in setup.get("notes", []) if n.get("error")]
    limit = setup.get("room", {}).get("vram_limit_gb")
    ctxs = setup_models(setup)
    for p in probes:
        vram, tag = p.get("vram_gb"), p["tag"]
        if "context" not in p:
            finds.append(f"{tag}: the engine log has no 'loaded' line")
            continue
        if limit and vram is not None and vram > limit + 0.5:  # 0.0 is "no limit" in the plan
            finds.append(f"{tag}: the engine uses {vram:.2f} GB of VRAM, the setup budget is {limit:.2f} GB")
        if p["context"] < min(p["asked_context"], ctxs.get(p["model"], p["asked_context"])):
            finds.append(f"{tag}: the engine planned {p['context']} positions, setup offers {ctxs.get(p['model'])}")
    return finds


def cmd_compare(a: argparse.Namespace) -> int:
    setup = json.loads(Path(a.setup).read_text())
    probes = [json.loads(Path(f).read_text()) for f in sorted(a.probes)]
    finds = compare(setup, probes)
    hw, room = setup.get("hardware", {}), setup.get("room", {})
    print(
        f"setup: backend {hw.get('backend')}, class {hw.get('class')}, VRAM budget {room.get('vram_limit_gb')} GB, "
        f"models {sorted(setup_models(setup))}"
    )
    for p in probes:
        print(
            f"engine {p['tag']}: context {p.get('context')} of {p['asked_context']} asked, KV {p.get('kv_format')} "
            f"{p.get('kv_gb')} GB in {p.get('kv_where')}, fast {p.get('kv_fast_ctx')}, VRAM {p.get('vram_gb')} GB, "
            f"pinned {p.get('pinned_gb')} GB, RSS {p.get('rss_gb', 0):.1f} GB"
        )
    print("\n".join(["DIFFERENCE: " + f for f in finds]) or "setup and engine agree")
    return 1 if finds else 0


def cmd_summary(a: argparse.Namespace) -> int:
    rows = [line.split("\t") for line in Path(a.steps).read_text().splitlines() if line]
    print("| Step | Result | Planned min | Min | Planned GB | Disk change GB | Free GB after |")
    print("|---|---|---|---|---|---|---|")
    total = 0.0
    for r in rows:
        print("| " + " | ".join([r[0] + " " + r[1], *r[2:]]) + " |")
        total += float(r[4]) if len(r) > 4 and r[4] not in ("", "-") else 0.0
    print(f"\nTotal measured: {total:.0f} min")
    logs = Path(a.steps).parent / "logs"
    for r in rows:
        if r[2].startswith("FAILED") and (logs / f"{r[0]}.log").exists():
            tail = (logs / f"{r[0]}.log").read_text(errors="replace").splitlines()[-30:]
            print(f"\n{r[0]}: {r[2]}, the last {len(tail)} lines of its log\n")
            print("\n".join("    " + line for line in tail))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--server", required=True)
    p.add_argument("--model", required=True, help="GGUF file")
    p.add_argument("--name", required=True, help="model key (ornith, bolt, coder, inkling, ministral)")
    p.add_argument("--tag", required=True)
    p.add_argument("--ctx", type=int, default=262144)
    p.add_argument("--port", type=int, default=8671)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--env", action="append", default=[], help="NAME=VALUE for the server")
    p.add_argument("--out", required=True, help="result JSON; the server log is written next to it")
    p.set_defaults(fn=cmd_probe)
    b = sub.add_parser("abort")
    for arg in ("--server", "--model", "--name", "--tag", "--out", "--corpus"):
        b.add_argument(arg, required=True)
    b.add_argument("--ctx", type=int, default=98304)
    b.add_argument("--tokens", type=int, default=60000)
    b.add_argument("--after", type=float, default=5.0, help="seconds into the prompt when the client disconnects")
    b.add_argument("--port", type=int, default=8671)
    b.add_argument("--timeout", type=int, default=1800)
    b.add_argument("--env", action="append", default=[])
    b.set_defaults(fn=cmd_abort)
    c = sub.add_parser("compare")
    c.add_argument("--setup", required=True)
    c.add_argument("probes", nargs="+")
    c.set_defaults(fn=cmd_compare)
    s = sub.add_parser("summary")
    s.add_argument("steps")
    s.set_defaults(fn=cmd_summary)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
