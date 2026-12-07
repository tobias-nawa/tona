# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for scripts/bench-effort.py (no network, no GPU)."""

from __future__ import annotations

import io
import json
import subprocess
import sys

from conftest import load_script

be = load_script("scripts/bench-effort.py")


class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_ask_levels_sampling_and_count_tokens(monkeypatch):
    seen_bodies = []

    def fake_urlopen(req, timeout=60):
        body = json.loads(req.data.decode())
        seen_bodies.append((req.full_url, body))
        if req.full_url.endswith("/count_tokens"):
            return FakeResp(json.dumps({"input_tokens": len(body["messages"][0]["content"])}).encode())
        return FakeResp(
            json.dumps(
                {
                    "content": [
                        {"type": "thinking", "thinking": "step 1"},
                        {"type": "text", "text": "```python\ndef add(a, b): return a + b\n```"},
                    ],
                    "stop_reason": "end_turn",
                    "usage": {"output_tokens": 42},
                }
            ).encode()
        )

    monkeypatch.setattr(be.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("SAMPLING", "0.2,0.9,40,7")

    think, text, stop, out_tok, dt = be.ask("http://local", "hi", "off", 1000)
    assert think == "step 1" and "def add" in text and stop == "end_turn" and out_tok == 42 and dt >= 0
    assert seen_bodies[-1][1]["thinking"] == {"type": "disabled"}
    assert seen_bodies[-1][1]["temperature"] == 0.2 and seen_bodies[-1][1]["seed"] == 7

    be.ask("http://local", "hi", "budget:512", 1000)
    assert seen_bodies[-1][1]["thinking"] == {"type": "enabled", "budget_tokens": 512}
    assert seen_bodies[-1][1]["output_config"] == {"effort": "high"}

    monkeypatch.delenv("SAMPLING", raising=False)
    be.ask("http://local", "hi", "medium", 1000)
    assert seen_bodies[-1][1]["thinking"] == {"type": "adaptive"}
    assert seen_bodies[-1][1]["output_config"] == {"effort": "medium"}
    assert "temperature" not in seen_bodies[-1][1]

    assert be.count_tokens("http://local", "hello") == 5
    assert be.count_tokens("http://local", "") == 1  # empty string sends "."


def test_limits_and_check(monkeypatch):
    rlimits = []
    monkeypatch.setattr(be.resource, "setrlimit", lambda k, v: rlimits.append((k, v)))
    be.limits()
    assert (be.resource.RLIMIT_AS, (2 << 30, 2 << 30)) in rlimits
    assert (be.resource.RLIMIT_CPU, (30, 30)) in rlimits

    # Real child execution with mocked preexec_fn so rlimits stay untouched
    monkeypatch.setattr(be, "limits", lambda: None)
    ok, err = be.check("def sq(x): return x * x", "assert sq(4) == 16")
    assert ok and err == ""

    ok2, err2 = be.check("def sq(x): return x + 1", "assert sq(4) == 16")
    assert not ok2 and err2 and "AssertionError" in err2[0]

    # TimeoutExpired branch
    def raise_timeout(*_a, **_k):
        raise subprocess.TimeoutExpired("py", 60)

    monkeypatch.setattr(be.subprocess, "run", raise_timeout)
    assert be.check("while True: pass", "") == (False, "time limit")


def test_run_task_print_summary_and_main(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(be, "TASKS", {"demo": ("def f(x):", "Return x + 1", "assert f(2) == 3")})
    monkeypatch.setattr(be, "limits", lambda: None)

    responses = [
        ("thinking text", "```python\ndef f(x): return x + 1\n```", "end_turn", 20, 0.5),
        ("", "no fence here", "end_turn", 10, 0.2),
    ]
    monkeypatch.setattr(be, "ask", lambda *_a: responses.pop(0))
    monkeypatch.setattr(be, "count_tokens", lambda _u, s: len(s) + 1)

    monkeypatch.setattr(sys, "argv", ["bench-effort.py", "http://local", "high,off", "demo"])
    be.main()

    out = capsys.readouterr().out
    assert "high" in out and "off" in out and "1/1 passed" in out and "0/1 passed" in out
    logs = list((tmp_path / "work/effort").glob("*.jsonl"))
    assert len(logs) == 1
    rows = [json.loads(line) for line in logs[0].read_text().splitlines()]
    assert rows[0]["ok"] is True and rows[1]["ok"] is False and rows[1]["err"] == "no code block"
