# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/build-lock.sh: one build at a time per build directory, other directories run side by side."""

import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import ROOT

pytestmark = pytest.mark.skipif(not shutil.which("flock"), reason="flock")
LOCK = str(ROOT / "scripts" / "build-lock.sh")


def _wait_path(path, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert time.monotonic() < deadline, f"timed out waiting for {path}"
        time.sleep(0.01)


def _cleanup(*procs: subprocess.Popen) -> None:
    for p in procs:
        if p.poll() is None:
            p.kill()
            p.wait(5)


def start(build_dir, log, name, started=None, release=None):
    lines = ["import pathlib, time", f"open({str(log)!r}, 'a').write('{name}+')"]
    if started is not None:
        lines.append(f"pathlib.Path({str(started)!r}).write_text('1')")
    if release is not None:
        lines.append("deadline = time.monotonic() + 10.0")
        lines.append(
            f"while not pathlib.Path({str(release)!r}).exists() and time.monotonic() < deadline: time.sleep(0.01)"
        )
    lines.append(f"open({str(log)!r}, 'a').write('{name}-')")
    return subprocess.Popen([LOCK, str(build_dir), sys.executable, "-c", "\n".join(lines)])


def _wait_blocked_on_flock(proc: subprocess.Popen, timeout: float = 10.0) -> None:
    comm = Path(f"/proc/{proc.pid}/comm")
    if not comm.exists():
        return
    deadline = time.monotonic() + timeout
    while comm.exists() and comm.read_text().strip() != "flock":
        assert time.monotonic() < deadline, f"timed out waiting for pid {proc.pid} to exec flock"
        time.sleep(0.01)


def test_two_builds_of_one_directory_run_one_after_the_other(tmp_path):
    log = tmp_path / "log"
    a_started, a_release = tmp_path / "a.started", tmp_path / "a.release"
    procs: list[subprocess.Popen] = []
    try:
        first = start(tmp_path / "b", log, "a", started=a_started, release=a_release)
        procs.append(first)
        _wait_path(a_started)
        second = start(tmp_path / "b", log, "b")
        procs.append(second)
        _wait_blocked_on_flock(second)
        assert second.poll() is None and log.read_text() == "a+"  # b stays blocked while a holds the lock
        a_release.write_text("1")
        assert first.wait(10) == 0 and second.wait(10) == 0
    finally:
        a_release.touch()
        _cleanup(*procs)
    assert log.read_text() == "a+a-b+b-"  # b started only after a had ended


def test_builds_of_two_directories_overlap(tmp_path):
    log = tmp_path / "log"
    a_started, a_release = tmp_path / "a.started", tmp_path / "a.release"
    b_started = tmp_path / "b.started"
    procs: list[subprocess.Popen] = []
    try:
        first = start(tmp_path / "b1", log, "a", started=a_started, release=a_release)
        procs.append(first)
        _wait_path(a_started)
        second = start(tmp_path / "b2", log, "b", started=b_started)
        procs.append(second)
        _wait_path(b_started)
        a_release.write_text("1")
        assert first.wait(10) == 0 and second.wait(10) == 0
    finally:
        a_release.touch()
        _cleanup(*procs)
    assert log.read_text().startswith("a+b+")  # b started while a was still running


def test_the_exit_code_of_the_command_passes_through(tmp_path):
    done = subprocess.run([LOCK, str(tmp_path / "b"), sys.executable, "-c", "raise SystemExit(7)"], check=False)
    assert done.returncode == 7


def test_the_lock_is_free_after_a_failed_build(tmp_path):
    subprocess.run([LOCK, str(tmp_path / "b"), sys.executable, "-c", "raise SystemExit(1)"], check=False)
    again = subprocess.run([LOCK, str(tmp_path / "b"), sys.executable, "-c", "pass"], timeout=10, check=False)
    assert again.returncode == 0


def test_a_call_without_a_command_is_refused(tmp_path):
    done = subprocess.run([LOCK, str(tmp_path / "b")], capture_output=True, text=True, check=False)
    assert done.returncode == 2 and "usage" in done.stderr
