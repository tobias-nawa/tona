# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/build-lock.sh: one build at a time per build directory, other directories run side by side."""

import shutil
import subprocess
import sys
import time

import pytest
from conftest import ROOT

pytestmark = pytest.mark.skipif(not shutil.which("flock"), reason="flock")
LOCK = str(ROOT / "scripts" / "build-lock.sh")


def start(build_dir, log, name, seconds=0.6):
    write = f"open({str(log)!r}, 'a').write"
    code = f"import time; {write}('{name}+'); time.sleep({seconds}); {write}('{name}-')"
    return subprocess.Popen([LOCK, str(build_dir), sys.executable, "-c", code])


def test_two_builds_of_one_directory_run_one_after_the_other(tmp_path):
    log = tmp_path / "log"
    first = start(tmp_path / "b", log, "a")
    time.sleep(0.2)
    second = start(tmp_path / "b", log, "b")
    assert first.wait(10) == 0 and second.wait(10) == 0
    assert log.read_text() == "a+a-b+b-"  # b started only after a had ended


def test_builds_of_two_directories_overlap(tmp_path):
    log = tmp_path / "log"
    first = start(tmp_path / "b1", log, "a")
    time.sleep(0.2)
    second = start(tmp_path / "b2", log, "b")
    assert first.wait(10) == 0 and second.wait(10) == 0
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
