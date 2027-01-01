#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Host side of scripts/test-install-container.sh: test key, mini model, catalog, signed release, web server, chat.

  prep  --dir D             write the test key, the mini model and the catalog; print the public key line
  serve --dir D --build B   sign a release of the binaries in B, serve it and the model repository on 127.0.0.1
  diff  A.json B.json A.txt B.txt   compare hardware and recommendation of two `tona setup` runs
  chat  --port P            wait until the server answers on P, then send one chat request

The key is kept in D, so a build made once keeps trusting later releases. Reuses the helpers of tools/e2e_cpu.py.
"""

import argparse
import contextlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import e2e_cpu  # noqa: E402
import mini_token_check  # noqa: E402
import minisign_py  # noqa: E402


def load_key(work: Path) -> minisign_py.Key:
    path = work / "key.json"
    if path.is_file():
        data = json.loads(path.read_text())
        return minisign_py.Key(bytes.fromhex(data["seed"]), bytes.fromhex(data["key_id"]))
    key = minisign_py.Key()
    path.write_text(json.dumps({"seed": key.seed.hex(), "key_id": key.key_id.hex()}))
    path.chmod(0o600)
    return key


def model_file(work: Path) -> Path:
    return Path(mini_token_check.build_model("ornith", str(work / "models")))


def prep(work: Path) -> None:
    work.mkdir(parents=True, exist_ok=True)
    key = load_key(work)
    e2e_cpu.write_catalog(work, model_file(work))
    print(key.public_line)


def serve(work: Path, build: Path) -> None:
    key = load_key(work)
    web = work / "web"
    shutil.rmtree(web, ignore_errors=True)
    e2e_cpu.make_release(web, build, key)
    hub = web / "hub" / "e2e" / e2e_cpu.MODEL_ID / "resolve" / e2e_cpu.REVISION
    hub.mkdir(parents=True)
    shutil.copy2(model_file(work), hub / e2e_cpu.MODEL_FILE)
    server, port = e2e_cpu.serve(web)
    (work / "web.port").write_text(str(port))
    print(f"serving on 127.0.0.1:{port}", flush=True)
    try:
        while True:  # the shell script stops this process when the container run ends
            time.sleep(3600)
    finally:
        server.shutdown()


def chat(port: int, seconds: int) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        with (
            contextlib.suppress(urllib.error.URLError, OSError, ValueError),
            urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=2) as r,
        ):
            if json.load(r).get("ready"):
                break
        time.sleep(0.5)
    else:
        raise SystemExit(f"the server on port {port} was not ready after {seconds} s")
    e2e_cpu.chat(port)


# What must be equal on the host and in the container. Disk space differs by design. Adjust here when setup changes.
COMPARE_HARDWARE_DROP = {"disk_free_bytes"}


def summary(path: str) -> dict:
    data = json.loads(Path(path).read_text())
    hardware = {k: v for k, v in data.get("hardware", {}).items() if k not in COMPARE_HARDWARE_DROP}
    models = [(m.get("role"), m.get("id")) for m in data.get("models", [])]
    return {"hardware": hardware, "models": models, "drafter": data.get("drafter"), "room": data.get("room")}


def printed(path: str) -> list[str]:
    """Hardware lines of `tona setup --print`: CPU, RAM size (not free or speed), every GPU with its VRAM, backend."""
    lines = []
    for line in Path(path).read_text().splitlines():
        key, _, rest = line.partition(":")
        if key == "RAM":
            rest = rest.split("(")[0]
        if key in {"CPU", "RAM", "GPU", "Backend", "Class", "Support"}:
            lines.append(f"{key}:{rest.strip()}")
    return lines


def diff(host: str, box: str, host_print: str, box_print: str) -> int:
    a, b = summary(host), summary(box)
    a["detected"], b["detected"] = printed(host_print), printed(box_print)
    bad = [k for k in sorted(a) if a[k] != b[k]]
    for key in sorted(a):
        print(f"{'DIFF' if key in bad else 'same'}  {key}: host={json.dumps(a[key])}")
        if key in bad:
            print(f"      {' ' * len(key)}  box ={json.dumps(b[key])}")
    return 1 if bad else 0


def main_args(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prep", "serve"):
        p = sub.add_parser(name)
        p.add_argument("--dir", required=True)
        if name == "serve":
            p.add_argument("--build", required=True)
    d = sub.add_parser("diff")
    d.add_argument("host")
    d.add_argument("box")
    d.add_argument("host_print")
    d.add_argument("box_print")
    c = sub.add_parser("chat")
    c.add_argument("--port", type=int, required=True)
    c.add_argument("--seconds", type=int, default=180)
    a = ap.parse_args(argv)
    os.umask(0o077)
    if a.cmd == "prep":
        prep(Path(a.dir).resolve())
    elif a.cmd == "serve":
        serve(Path(a.dir).resolve(), Path(a.build).resolve())
    elif a.cmd == "diff":
        return diff(a.host, a.box, a.host_print, a.box_print)
    else:
        chat(a.port, a.seconds)
    return 0


if __name__ == "__main__":
    sys.exit(main_args(sys.argv[1:]))
