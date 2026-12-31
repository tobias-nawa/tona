# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for tools/mem_balloon.py with tiny mappings and mocked clocks."""

from __future__ import annotations

import argparse
import io
import subprocess
import sys

import mem_balloon as mb
import pytest


def make_args(**over) -> argparse.Namespace:
    base = {
        "log": "out.log",
        "rates": "1",
        "targets": "0.00001",
        "phase_s": 1.0,
        "hold_s": 0.5,
        "rest_s": 0.5,
        "limit_s": 100.0,
        "swap_brake_gb": 2.0,
        "min_free_gb": 0.0,
    }
    base.update(over)
    return argparse.Namespace(**base)


def test_pressure_and_swap_darwin_and_linux(monkeypatch):
    monkeypatch.setattr(mb.sys, "platform", "linux")
    assert mb.pressure_level() == 0

    meminfo = "MemTotal: 1000 kB\nSwapTotal: 2048 kB\nSwapFree: 512 kB\n"
    monkeypatch.setattr("builtins.open", lambda *_a, **_k: io.StringIO(meminfo))
    assert mb.swap_used() == (2048 - 512) * 1024.0

    monkeypatch.setattr(mb.sys, "platform", "darwin")
    monkeypatch.setattr(
        mb.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd, 0, stdout="2\n" if "pressure" in cmd[-1] else "total = 1024.00M  used = 128.50M  free = 895.50M\n"
        ),
    )
    assert mb.pressure_level() == 2
    assert mb.swap_used() == pytest.approx(128.5 * 2**20)

    monkeypatch.setattr(mb, "sysctl", lambda _name: "bad")
    assert mb.pressure_level() == 0
    assert mb.swap_used() == 0.0


def test_balloon_grow_cycle_and_brakes(monkeypatch):
    monkeypatch.setattr(mb, "CHUNK", 4096)
    monkeypatch.setattr(mb, "pressure_level", lambda: 1)
    monkeypatch.setattr(mb, "swap_used", lambda: 0.0)
    monkeypatch.setattr(mb.time, "sleep", lambda _s: None)

    now = [100.0]

    def tick():
        now[0] += 0.6
        return now[0]

    monkeypatch.setattr(mb.time, "time", tick)
    log = io.StringIO()
    b = mb.Balloon(log, make_args(hold_s=0.5, rest_s=0.5))
    b.cycle(target_gb=8192 / 1e9, rate_gbs=1.0)
    assert b.held() == 0
    text = log.getvalue()
    assert "cycle to" in text and "held" in text

    # Critical memory pressure triggers stop()
    monkeypatch.setattr(mb, "pressure_level", lambda: 4)
    with pytest.raises(SystemExit) as exc:
        b.check()
    assert exc.value.code == 0 and "critical memory pressure" in log.getvalue()

    # Swap growth triggers stop()
    monkeypatch.setattr(mb, "pressure_level", lambda: 1)
    monkeypatch.setattr(mb, "swap_used", lambda: 3.0e9)
    with pytest.raises(SystemExit) as exc2:
        b.check()
    assert exc2.value.code == 0 and "swap grew more than" in log.getvalue()

    # Time limit triggers stop()
    monkeypatch.setattr(mb, "swap_used", lambda: 0.0)
    b.args.limit_s = 0.01
    with pytest.raises(SystemExit) as exc3:
        b.check()
    assert exc3.value.code == 0 and "time limit" in log.getvalue()


def test_balloon_main_runs_phases_and_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(mb, "CHUNK", 4096)
    monkeypatch.setattr(mb, "pressure_level", lambda: 0)
    monkeypatch.setattr(mb, "swap_used", lambda: 0.0)
    monkeypatch.setattr(mb.time, "sleep", lambda _s: None)
    monkeypatch.setattr(mb.signal, "signal", lambda *_a: None)
    monkeypatch.setattr(mb.signal, "alarm", lambda *_a: None)

    now = [0.0]

    def tick():
        now[0] += 0.5
        return now[0]

    monkeypatch.setattr(mb.time, "time", tick)
    log_path = tmp_path / "balloon.log"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mem_balloon.py",
            str(log_path),
            "--rates",
            "1",
            "--targets",
            "0.000004",
            "--phase-s",
            "1.0",
            "--hold-s",
            "0.2",
            "--rest-s",
            "0.2",
            "--limit-s",
            "100",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        mb.main()
    assert exc.value.code == 0
    assert "all phases done" in log_path.read_text()


def test_mem_available_reads_a_positive_number():
    assert mb.mem_available() > 0


def test_min_free_brake_ends_the_balloon(tmp_path):
    args = make_args(min_free_gb=1e6)  # more than any machine has
    with open(tmp_path / "log", "w") as log:
        b = mb.Balloon(log, args)
        with pytest.raises(SystemExit):
            b.check()
