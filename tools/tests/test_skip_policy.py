# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The skip rule of the Python job (#1645): a skip for a reason the job did not list turns the run red."""

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

SUITE = """
import pytest

def test_ok():
    pass

def test_known():
    pytest.skip("PowerShell (pwsh) is not installed")

def test_new_reason():
    pytest.skip("a package nobody listed is missing")
"""


def run_pytest(tmp_path: Path, *expected: str, suite: str = SUITE) -> subprocess.CompletedProcess:
    (tmp_path / "test_inner.py").write_text(suite)
    (tmp_path / "test_other.py").write_text("def test_other():\n    pass\n")
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    args = [sys.executable, "-m", "pytest", "-p", "skip_policy", "-q", "-p", "no:cacheprovider", str(tmp_path)]
    for pattern in expected:
        args += ["--expected-skip", pattern]
    env = {**os.environ, "PYTHONPATH": str(HERE)}
    return subprocess.run(args, cwd=tmp_path, env=env, capture_output=True, text=True, check=False)


def test_new_skip_reason_is_red(tmp_path):
    result = run_pytest(tmp_path, "PowerShell")
    assert result.returncode == 1
    assert "a package nobody listed is missing" in result.stdout
    assert "test_inner.py::test_new_reason" in result.stdout
    assert "PowerShell (pwsh) is not installed\n" not in result.stdout.split("unexpected skips")[-1]


def test_all_reasons_listed_is_green(tmp_path):
    result = run_pytest(tmp_path, "PowerShell", "nobody listed")
    assert result.returncode == 0, result.stdout


def test_without_a_list_the_rule_is_off(tmp_path):
    assert run_pytest(tmp_path).returncode == 0


def test_a_failing_test_keeps_its_own_status(tmp_path):
    result = run_pytest(tmp_path, "PowerShell", "nobody listed", suite=SUITE + "\ndef test_bad():\n    assert 0\n")
    assert result.returncode == 1


def test_module_level_skip_is_checked_too(tmp_path):
    suite = 'import pytest\npytest.importorskip("no_such_package_for_the_rule")\n\ndef test_x():\n    pass\n'
    assert run_pytest(tmp_path, "PowerShell", suite=suite).returncode == 1
    assert run_pytest(tmp_path, "no_such_package", suite=suite).returncode == 0
