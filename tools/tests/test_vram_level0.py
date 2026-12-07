# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for tools/vram_level0.py and tools/vram_balloon.py without a GPU."""

from __future__ import annotations

import argparse
import io
import json
import signal
import subprocess
from pathlib import Path

import pytest
import vram_balloon as vb
import vram_guard as vg
import vram_level0 as vl


class FakeProc:
    def __init__(self, pid: int = 1234, stdout_lines: list[str] | None = None, poll_seq: list | None = None):
        self.pid = pid
        self.stdout = io.StringIO("".join(stdout_lines or []))
        self._poll_seq = list(poll_seq) if poll_seq is not None else [None]
        self.signals: list[int] = []
        self.killed = False
        self.terminated = False
        self.timeout_on_wait = False

    def poll(self):
        return self._poll_seq.pop(0) if len(self._poll_seq) > 1 else self._poll_seq[0]

    def send_signal(self, sig):
        self.signals.append(sig)
        if not self.timeout_on_wait:
            self._poll_seq = [0]

    def wait(self, timeout=None):
        if self.timeout_on_wait and not self.killed:
            raise subprocess.TimeoutExpired("fake", timeout or 1)
        return 0

    def kill(self):
        self.killed = True
        self._poll_seq = [-9]

    def terminate(self):
        self.terminated = True


class FakeKlog:
    def __init__(self, abort_line: str | None = None):
        self.abort_line = abort_line
        self.started = False
        self.closed = False

    def start(self):
        self.started = True

    def close(self):
        self.closed = True


def make_args(run_dir: Path, **over) -> argparse.Namespace:
    base = {
        "arm": "default",
        "run_dir": run_dir,
        "build": "b1",
        "port": 8099,
        "reserve_mb": 3072,
        "ctx": 8192,
        "model": "m.gguf",
        "drafter": "d.gguf",
        "memory_max": "54G",
        "base_s": 0.1,
        "balloon_max_s": 0.1,
        "after_s": 0.1,
    }
    base.update(over)
    return argparse.Namespace(**base)


def test_recorder_decode_loop_and_canary(monkeypatch):
    rec = vl.Recorder()
    calls = {"n": 0}

    def fake_post(url, path, body, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"timings": {"predicted_per_second": 42.5}}
        raise RuntimeError("boom")

    monkeypatch.setattr(vl.ab_server, "post", fake_post)
    rec.decode_loop("http://127.0.0.1:8099")
    assert len(rec.decodes) == 1 and rec.decodes[0][1] == 42.5
    assert rec.decode_error == "decode request failed: RuntimeError"

    # Exception after stop is set should not record decode_error
    rec2 = vl.Recorder()

    def stop_and_fail(url, path, body, timeout):
        rec2.stop.set()
        raise RuntimeError("shutdown")

    monkeypatch.setattr(vl.ab_server, "post", stop_and_fail)
    rec2.decode_loop("http://127.0.0.1:8099")
    assert rec2.decode_error is None

    # read_canary parses valid JSON, ignores junk, captures errors
    proc = FakeProc(
        stdout_lines=[
            "not json\n",
            json.dumps({"us": 1200}) + "\n",
            json.dumps({"error": "vkQueueSubmit", "code": -4}) + "\n",
        ]
    )
    rec.read_canary(proc)
    assert len(rec.canary) == 1 and rec.canary[0][1] == 1200
    assert rec.canary_error == "canary: vkQueueSubmit (-4)"


def test_evicted_ms_percentile_phase_summary_and_balloon_events(tmp_path, monkeypatch):
    good = tmp_path / "evicted_ms_1"
    bad = tmp_path / "evicted_ms_2"
    good.write_text("17\n")
    bad.write_text("not_an_int\n")
    monkeypatch.setattr(vl.glob, "glob", lambda _pat: [str(good), str(bad)])
    assert vl.evicted_ms(99) == 17
    monkeypatch.setattr(vl.glob, "glob", lambda _pat: [])
    assert vl.evicted_ms(99) is None

    assert vl.percentile([], 0.5) is None
    assert vl.percentile([10.0, 20.0, 30.0], 0.5) == 20.0

    rec = vl.Recorder()
    rec.decodes = [(1.0, 50.0), (2.0, 70.0), (9.0, 10.0)]
    rec.canary = [(1.5, 500.0), (2.5, 1500.0)]
    samples = [{"t": 1.2, "free_mib": 4000}, {"t": 2.2, "free_mib": 3200}, {"t": 2.3, "free_mib": None}]
    ps = vl.phase_summary(rec, 1.0, 5.0, samples)
    assert ps["decode_requests"] == 2 and ps["decode_tok_s_mean"] == 60.0
    assert ps["canary_submissions"] == 2 and ps["canary_us_max"] == 1500.0 and ps["free_mib_min"] == 3200

    assert vl.balloon_events(tmp_path) == []
    (tmp_path / "balloon.jsonl").write_text('{"event": "start"}\n{"event": "step"}\n')
    assert [e["event"] for e in vl.balloon_events(tmp_path)] == ["start", "step"]


def test_job_wait_balloon_phases_and_shutdown(tmp_path, monkeypatch):
    monkeypatch.setattr(vl.vg, "pick_card", lambda: tmp_path)
    monkeypatch.setattr(vl.vg, "read_free", lambda _d: 4096 * vg.MIB)
    monkeypatch.setattr(vl.vg, "read_counter", lambda _d, _n: 512 * vg.MIB)
    monkeypatch.setattr(vl.vram_balloon, "KernelLog", FakeKlog)
    monkeypatch.setattr(vl.signal, "signal", lambda *_a: None)
    monkeypatch.setattr(vl.time, "sleep", lambda _s: None)

    now = [100.0]

    def fake_time():
        now[0] += 0.2
        return now[0]

    monkeypatch.setattr(vl.time, "time", fake_time)
    args = make_args(tmp_path, base_s=0.3, balloon_max_s=0.3, after_s=0.3)
    job = vl.Job(args)
    job.procs["canary"] = FakeProc(pid=11)

    spawned = []

    def fake_popen(cmd, **_kw):
        p = FakeProc(pid=20 + len(spawned), poll_seq=[None, None])
        spawned.append((cmd, p))
        return p

    monkeypatch.setattr(vl.subprocess, "Popen", fake_popen)
    bounds = vl.run_phases(job)
    assert set(bounds) == {"base", "balloon", "after"}
    assert job.samples and job.samples[0]["free_mib"] == 4096 and job.samples[0]["gtt_used_mib"] == 512

    # Timeout kill path on stop_balloon and shutdown
    stuck = FakeProc(pid=99, poll_seq=[None, None, None])
    stuck.timeout_on_wait = True
    job.stop_balloon(stuck)
    assert stuck.killed

    stuck2 = FakeProc(pid=100, poll_seq=[None, None])
    stuck2.timeout_on_wait = True
    job.procs["watchdog"] = stuck2
    stopped = []
    monkeypatch.setattr(vl.ab_server, "stop_server", stopped.append)
    monkeypatch.setattr(vl.ab_server, "wait_gpu_memory_free", lambda: stopped.append("gpu"))
    vl.shutdown(job, FakeProc(pid=50))
    assert stuck2.killed and job.klog.closed and len(stopped) == 2


def test_job_phases_early_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(vl.vg, "pick_card", lambda: tmp_path)
    monkeypatch.setattr(vl.vg, "read_free", lambda _d: 4096 * vg.MIB)
    monkeypatch.setattr(vl.vg, "read_counter", lambda _d, _n: 0)
    monkeypatch.setattr(vl.vram_balloon, "KernelLog", FakeKlog)
    monkeypatch.setattr(vl.signal, "signal", lambda *_a: None)
    monkeypatch.setattr(vl.time, "sleep", lambda _s: None)

    args = make_args(tmp_path, base_s=1.0, balloon_max_s=1.0, after_s=1.0)
    (tmp_path / "STOP").write_text("")
    job = vl.Job(args)
    bounds = vl.run_phases(job)
    assert list(bounds) == ["base"] and job.stop_why is not None

    # Early stop during balloon phase when balloon exits on its own
    (tmp_path / "STOP").unlink()
    now = [0.0]
    monkeypatch.setattr(vl.time, "time", lambda: now.__setitem__(0, now[0] + 0.6) or now[0])
    job2 = vl.Job(make_args(tmp_path, base_s=0.3, balloon_max_s=5.0, after_s=0.3))
    job2.procs["canary"] = FakeProc(pid=12)
    exiting = FakeProc(pid=22, poll_seq=[0])
    monkeypatch.setattr(vl.subprocess, "Popen", lambda _cmd, **_kw: exiting)
    bounds2 = vl.run_phases(job2)
    assert "balloon" in bounds2 and "after" in bounds2


def test_level0_run_and_main(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(vl.vram_balloon, "KernelLog", FakeKlog)
    monkeypatch.setattr(vl.signal, "signal", lambda *_a: None)

    # No GPU error
    monkeypatch.setattr(vl.vg, "pick_card", lambda: None)
    with pytest.raises(SystemExit, match="no discrete GPU"):
        vl.run(make_args(tmp_path))

    # STOP file present error
    monkeypatch.setattr(vl.vg, "pick_card", lambda: tmp_path)
    (tmp_path / "STOP").write_text("")
    with pytest.raises(SystemExit, match="STOP file"):
        vl.run(make_args(tmp_path))
    (tmp_path / "STOP").unlink()

    # Full run via main()
    monkeypatch.setattr(vl.vg, "read_free", lambda _d: 4096 * vg.MIB)
    monkeypatch.setattr(vl.vg, "read_counter", lambda _d, _n: 128 * vg.MIB)
    monkeypatch.setattr(vl.ab_server, "check_port", lambda _p: None)
    monkeypatch.setattr(vl.ab_server, "start_server", lambda _c, _a, _l: FakeProc(pid=77))
    monkeypatch.setattr(vl.ab_server, "wait_ready", lambda _s, _p, _t: None)
    monkeypatch.setattr(vl.ab_server, "stop_server", lambda _s: None)
    monkeypatch.setattr(vl.ab_server, "wait_gpu_memory_free", lambda: None)
    monkeypatch.setattr(vl.ab_server, "post", lambda *_a: {"timings": {"predicted_per_second": 55.0}})
    monkeypatch.setattr(vl.subprocess, "Popen", lambda _c, **_k: FakeProc(pid=88, stdout_lines=['{"us": 900}\n']))
    monkeypatch.setattr(vl.time, "sleep", lambda _s: None)
    monkeypatch.setattr(vl, "run_phases", lambda _j: {"base": (0.0, 1.0)})

    rc = vl.main(["--arm", "chunked", "--run-dir", str(tmp_path), "--base-s", "0.1"])
    assert rc == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["arm"] == "chunked" and summary["free_mib_server_ready"] == 4096
    assert (tmp_path / "samples.jsonl").exists()
    assert "chunked" in capsys.readouterr().out


class _FakeHipLib:
    def __init__(self, fail_init=False, fail_bus=False, bus=b"0000:03:00.0", fail_alloc=False):
        self.fail_init, self.fail_bus, self.bus, self.fail_alloc = fail_init, fail_bus, bus, fail_alloc
        self.freed: list[int] = []

    def hipInit(self, _):
        return 1 if self.fail_init else 0

    def hipSetDevice(self, _):
        return 0

    def hipDeviceGetPCIBusId(self, buf, _n, _dev):
        if self.fail_bus:
            return 1
        buf.value = self.bus
        return 0

    def hipMalloc(self, ptr_ref, _size):
        if self.fail_alloc:
            return 2
        ptr_ref._obj.value = 0x1000
        return 0

    def hipFree(self, ptr):
        self.freed.append(ptr.value)
        return 0


def test_vram_balloon_hip_and_threads(tmp_path, monkeypatch):
    fake_lib = _FakeHipLib()
    monkeypatch.setattr(vb.ctypes, "CDLL", lambda _p: fake_lib)
    monkeypatch.setattr(vb.vg, "same_card", lambda _b, _d: True)
    hip = vb.Hip(tmp_path)
    ptr = hip.alloc(64)
    assert ptr == 0x1000
    hip.release(ptr)
    assert fake_lib.freed == [0x1000]

    fake_lib.fail_alloc = True
    assert hip.alloc(64) is None

    monkeypatch.setattr(vb.ctypes, "CDLL", lambda _p: _FakeHipLib(fail_init=True))
    with pytest.raises(RuntimeError, match="hipInit"):
        vb.Hip(tmp_path)
    monkeypatch.setattr(vb.ctypes, "CDLL", lambda _p: _FakeHipLib(fail_bus=True))
    with pytest.raises(RuntimeError, match="hipDeviceGetPCIBusId"):
        vb.Hip(tmp_path)
    monkeypatch.setattr(vb.ctypes, "CDLL", lambda _p: _FakeHipLib())
    monkeypatch.setattr(vb.vg, "same_card", lambda _b, _d: False)
    monkeypatch.setattr(vb.vg, "bus_id_of", lambda _d: "0000:09:00.0")
    with pytest.raises(RuntimeError, match="guarded card"):
        vb.Hip(tmp_path)

    hb = vb.Heartbeat(tmp_path / "hb")
    hb.start()
    hb.stop.set()
    hb.join(timeout=2)
    assert (tmp_path / "hb").exists()

    kproc = FakeProc(stdout_lines=["normal line\n", "amdgpu 0000:03:00.0: GPU reset begin!\n"])
    monkeypatch.setattr(vb.subprocess, "Popen", lambda *_a, **_k: kproc)
    kl = vb.KernelLog()
    kl.run()
    kl.close()
    assert kl.abort_line is not None and kproc.terminated


def test_vram_balloon_main(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="--max-steps"):
        vb.main(["--run-dir", str(tmp_path), "--max-steps", "0"])
    monkeypatch.setattr(vb.vg, "pick_card", lambda: None)
    with pytest.raises(SystemExit, match="no discrete GPU"):
        vb.main(["--run-dir", str(tmp_path), "--max-steps", "2"])

    monkeypatch.setattr(vb.vg, "pick_card", lambda: tmp_path)
    monkeypatch.setattr(vb.vg, "same_card", lambda _b, _d: True)
    good_lib = _FakeHipLib()
    monkeypatch.setattr(vb.ctypes, "CDLL", lambda _p: good_lib)
    monkeypatch.setattr(vb, "KernelLog", FakeKlog)
    monkeypatch.setattr(vb.vg, "read_free", lambda _d: 4096 * vg.MIB)
    monkeypatch.setattr(vb.time, "sleep", lambda _s: None)
    monkeypatch.setattr(vb.signal, "signal", lambda *_a: None)
    assert vb.main(["--run-dir", str(tmp_path), "--max-steps", "2", "--hold-s", "0", "--pause-s", "0"]) == 0
    events = [json.loads(line)["event"] for line in (tmp_path / "balloon.jsonl").read_text().splitlines()]
    assert "start" in events and "step" in events and "released" in events and len(good_lib.freed) == 2
    assert signal.SIGTERM
