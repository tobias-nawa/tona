# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Inkling-2-Mini through the real tona-server: two chat requests over the OpenAI route, greedy.

Usage: api_inkling.py TONA_SERVER MODEL.gguf [DRAFTER.gguf]

Starts the server on a free port (never 8662) with a small context, waits for /health, asks a question with a known
answer and a second one that must give text, and stops the server by its PID. Needs the GPU and the model. With
DRAFTER.gguf the server starts as the setup starts it: with the DSpark drafter (--dflash).
"""

import json
import socket
import subprocess
import sys
import time
import urllib.request

MAX_WAIT_S = 600


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def chat(port: int, question: str) -> dict:
    body = {
        "model": "inkling",
        "max_tokens": 160,
        "temperature": 0,
        "messages": [{"role": "user", "content": question}],
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def wait_ready(server: subprocess.Popen, port: int) -> None:
    deadline = time.monotonic() + MAX_WAIT_S
    while time.monotonic() < deadline:
        if server.poll() is not None:
            sys.exit(f"api_inkling: the server exited with {server.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)
    sys.exit("api_inkling: the server did not become ready")


def main() -> int:
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        return 2
    port = free_port()
    drafter = ["--dflash", sys.argv[3]] if len(sys.argv) == 4 else []
    server = subprocess.Popen([sys.argv[1], sys.argv[2], *drafter, "--port", str(port), "--ctx", "4096"])
    try:
        wait_ready(server, port)
        first = chat(port, "What is 2+2? Answer in one short sentence.")["choices"][0]["message"]["content"]
        second = chat(port, "Write a Python function that reverses a string.")["choices"][0]["message"]["content"]
        print(f"answer 1: {first!r}\nanswer 2: {second[:80]!r}")
        if "4" not in first or len(second) < 20:
            print("FAILED")
            return 1
        print("all passed")
        return 0
    finally:
        server.terminate()
        server.wait(timeout=60)


if __name__ == "__main__":
    sys.exit(main())
