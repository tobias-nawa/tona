# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""tools/gates/go.py starts scripts/go.sh through Git Bash on Windows and directly elsewhere."""

import subprocess
from pathlib import Path

import go
import pytest


def test_targets_and_modules_cover_parse_and_windows_arm64():
    assert ("windows", "arm64") in go.TARGETS
    assert go.MODULES == ("app", "app/parse")


def test_vet_runs_both_modules_for_every_target(monkeypatch):
    calls: list[tuple[tuple[str, ...], str, dict[str, str] | None]] = []

    def fake_go(*args: str, cwd: str = "app", env: dict[str, str] | None = None):
        calls.append((args, cwd, env))
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(go, "go", fake_go)
    assert go.vet() == 0
    assert len(calls) == len(go.MODULES) * len(go.TARGETS)
    seen = {(cwd, env["GOOS"], env["GOARCH"]) for _, cwd, env in calls if env}
    assert ("app/parse", "windows", "arm64") in seen
    assert ("app", "windows", "arm64") in seen


def test_vuln_runs_both_modules(monkeypatch, tmp_path):
    (tmp_path / "toolchain").mkdir()
    (tmp_path / "toolchain/go.toml").write_text('[tools]\ngovulncheck = "golang.org/x/vuln/cmd/govulncheck@v1.0.0"\n')
    monkeypatch.setattr(go, "repo_root", lambda: tmp_path)
    seen: list[tuple[str, dict[str, str] | None]] = []

    def fake_go(*args: str, cwd: str = "app", env: dict[str, str] | None = None):
        seen.append((cwd, env))
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(go, "go", fake_go)
    assert go.vuln() == 0
    assert seen == [("app", {"CGO_ENABLED": "0"}), ("app/parse", {"CGO_ENABLED": "0"})]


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


def test_go_sh_disables_gowork_and_gotoolchain():
    script = (Path(__file__).resolve().parents[2] / "scripts/go.sh").read_text(encoding="utf-8")
    assert "export GOTOOLCHAIN=local" in script
    assert "export GOWORK=off" in script
