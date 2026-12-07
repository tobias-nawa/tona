# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""tools/gates/go.py starts scripts/go.sh through Git Bash on Windows and directly elsewhere."""

from pathlib import Path

import go
import pytest


def test_posix_runs_the_script_directly(monkeypatch):
    monkeypatch.setattr(go, "is_windows", lambda: False)
    assert go.go_command(Path("/r")) == [str(Path("/r") / "scripts/go.sh")]


def test_windows_runs_the_script_through_git_bash(monkeypatch):
    monkeypatch.setattr(go, "is_windows", lambda: True)
    monkeypatch.setattr(go, "git_bash", lambda: "C:/Git/bin/bash.exe")
    cmd = go.go_command(Path("/r"))
    assert cmd[0] == "C:/Git/bin/bash.exe"
    assert cmd[1].endswith("go.sh")


def test_git_bash_found_next_to_git(monkeypatch, tmp_path):
    (tmp_path / "cmd").mkdir()
    (tmp_path / "bin").mkdir()
    (tmp_path / "cmd/git.exe").write_text("")
    (tmp_path / "bin/bash.exe").write_text("")
    monkeypatch.setattr(go.shutil, "which", lambda _: str(tmp_path / "cmd/git.exe"))
    assert go.git_bash() == str(tmp_path / "bin/bash.exe")


def test_git_bash_missing_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(go.shutil, "which", lambda _: None)
    for var in ("ProgramFiles", "ProgramW6432", "LocalAppData"):
        monkeypatch.setenv(var, str(tmp_path))
    with pytest.raises(SystemExit, match="Git for Windows"):
        go.git_bash()
