# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The numbers and orchestration of the desktop latency sweep without a GPU (tools/desktop_latency.py)."""

import argparse
import io
import json
import subprocess

import desktop_latency as dl
import pytest


class FakeProc:
    def __init__(self, lines=None, poll_val=None, timeout=False):
        self.stdout = io.StringIO("".join(lines or []))
        self._poll = poll_val
        self._timeout = timeout
        self.killed = False
        self.signals = []

    def poll(self):
        return self._poll

    def send_signal(self, sig):
        self.signals.append(sig)
        if not self._timeout:
            self._poll = 0

    def wait(self, timeout=None):
        if self._timeout and not self.killed:
            raise subprocess.TimeoutExpired("canary", timeout or 1)
        return 0

    def kill(self):
        self.killed = True
        self._poll = -9


class FakeKlog:
    def __init__(self, abort_line=None):
        self.abort_line = abort_line
        self.started = False
        self.closed = False

    def start(self):
        self.started = True

    def close(self):
        self.closed = True


def test_frame_hit_rate_counts_the_budget_inclusive():
    assert dl.frame_hit_rate([1000, 16700, 16701, 50000]) == 0.5
    assert dl.frame_hit_rate([]) is None


def test_phase_summary_uses_only_the_window():
    canary = [(1.0, 100.0), (5.0, 1000.0), (6.0, 20000.0), (12.0, 99999.0)]
    rates = [(4.0, 70.0), (5.5, 80.0), (11.0, 10.0)]
    out = dl.phase_summary(canary, rates, 5.0, 10.0)
    assert out["canary_submissions"] == 2 and out["canary_us_max"] == 20000.0
    assert out["frame_hit_rate"] == 0.5
    assert out["tona_requests"] == 1 and out["tona_tok_s_mean"] == 80.0
    empty = dl.phase_summary([], [], 0.0, 1.0)
    assert empty["canary_us_p50"] is None and empty["frame_hit_rate"] is None


def test_env_must_be_tona_variables():
    assert dl.parse_env(["TONA_FREE_CUS=4"]) == {"TONA_FREE_CUS": "4"}
    with pytest.raises(SystemExit):
        dl.parse_env(["HSA_CU_MASK=0:0-3"])


def test_worker_prefill_decode_and_error(monkeypatch):
    seen = []

    def fake_post(url, path, body, timeout):
        seen.append(body)
        return {"timings": {"prompt_n": 2000, "prompt_ms": 1000.0, "predicted_per_second": 64.0}}

    monkeypatch.setattr(dl.ab_server, "post", fake_post)
    w = dl.Worker("http://x", "code")
    w.request("prefill")
    w.request("prefill")
    w.request("decode")
    heads = [b["messages"][0]["content"].split("\n")[0] for b in seen[:2]]
    assert heads[0] != heads[1]
    assert w.rates["prefill"][0][1] == 2000.0
    assert w.rates["decode"][0][1] == 64.0

    # Worker.run: idle -> decode -> error
    calls = {"n": 0}

    def fail_after_one(*_a):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"timings": {"predicted_per_second": 50.0}}
        raise RuntimeError("server down")

    monkeypatch.setattr(dl.ab_server, "post", fail_after_one)
    monkeypatch.setattr(dl.time, "sleep", lambda _s: setattr(w2, "mode", "decode"))
    w2 = dl.Worker("http://x", "code")
    w2.run()
    assert len(w2.rates["decode"]) == 1 and w2.error == "request failed: RuntimeError"


def test_canary_allowed_run_phases_and_shutdown(tmp_path, monkeypatch):
    monkeypatch.setattr(
        dl.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout='{"us": 100}\n'),
    )
    assert dl.canary_allowed("medium") is None

    monkeypatch.setattr(
        dl.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 1, stdout='{"error": "denied"}\n'),
    )
    assert "denied" in dl.canary_allowed("high")

    # run_phases full and early STOP
    monkeypatch.setattr(dl.time, "sleep", lambda _s: None)
    now = [0.0]
    monkeypatch.setattr(dl.time, "time", lambda: now.__setitem__(0, now[0] + 0.2) or now[0])
    args = argparse.Namespace(run_dir=tmp_path, idle_s=0.3, decode_s=0.3, prefill_s=0.3)
    rec = dl.vram_level0.Recorder()
    worker = dl.Worker("http://x", "p")
    klog = FakeKlog()
    bounds = dl.run_phases(args, rec, worker, klog)
    assert list(bounds) == ["idle", "decode", "prefill"] and worker.mode == "idle"

    (tmp_path / "STOP").write_text("")
    bounds2 = dl.run_phases(args, rec, worker, klog)
    assert list(bounds2) == ["idle"]

    # shutdown kills timed-out canary
    stuck = FakeProc(timeout=True)
    stopped = []
    monkeypatch.setattr(dl.ab_server, "stop_server", stopped.append)
    monkeypatch.setattr(dl.ab_server, "wait_gpu_memory_free", lambda: stopped.append("gpu"))
    dl.shutdown(stuck, FakeProc(), klog)
    assert stuck.killed and klog.closed and len(stopped) == 2


def test_run_and_main_denied_and_ok(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dl.signal, "signal", lambda *_a: None)
    monkeypatch.setattr(dl, "canary_allowed", lambda _p: '{"error": "EPERM"}')
    rc = dl.main(["--arm", "base", "--run-dir", str(tmp_path), "--canary-priority", "high"])
    assert rc == 3
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert "not_run" in saved

    # Full run with mocks
    monkeypatch.setattr(dl, "canary_allowed", lambda _p: None)
    monkeypatch.setattr(dl.ab_server, "check_port", lambda _p: None)
    monkeypatch.setattr(dl.vram_balloon, "KernelLog", FakeKlog)
    monkeypatch.setattr(dl.ab_server, "start_server", lambda _c, _a, _l: FakeProc())
    monkeypatch.setattr(dl.ab_server, "wait_ready", lambda _s, _p, _t: None)
    monkeypatch.setattr(dl.ab_server, "stop_server", lambda _s: None)
    monkeypatch.setattr(dl.ab_server, "wait_gpu_memory_free", lambda: None)
    monkeypatch.setattr(dl.ab, "load_corpus", lambda _p: "def f(): pass\n" * 100)
    monkeypatch.setattr(dl.ab_server, "prompt_for", lambda *_a: "prompt text")
    monkeypatch.setattr(
        dl.ab_server,
        "post",
        lambda *_a: {"timings": {"predicted_per_second": 70.0, "prompt_n": 100, "prompt_ms": 50.0}},
    )
    monkeypatch.setattr(dl.subprocess, "Popen", lambda *_a, **_k: FakeProc(lines=['{"us": 1200}\n']))
    monkeypatch.setattr(dl.time, "sleep", lambda _s: None)
    monkeypatch.setattr(dl, "run_phases", lambda _a, _r, _w, _k: {"idle": (0.0, 1.0), "decode": (1.0, 2.0)})

    rc2 = dl.main(["--arm", "cu4", "--run-dir", str(tmp_path), "--env", "TONA_FREE_CUS=4"])
    assert rc2 == 0
    out = json.loads((tmp_path / "summary.json").read_text())
    assert out["arm"] == "cu4" and out["env"] == {"TONA_FREE_CUS": "4"}
    assert "cu4" in capsys.readouterr().out
