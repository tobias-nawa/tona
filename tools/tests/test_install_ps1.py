# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Runs scripts/install.ps1 in PowerShell with a fake download and a fake setup (skipped without pwsh)."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
INSTALL_PS1 = ROOT / "scripts/install.ps1"


def _pwsh() -> str | None:
    """PowerShell for the script runs: on PATH, or the pinned copy under work/pwsh (see docs/contribute/testing.md)."""
    local = ROOT / "work/pwsh/pwsh"
    return shutil.which("pwsh") or (str(local) if local.is_file() else None)


# Stands in for the network, the file hash and the Authenticode check, so the script runs as written on any system.
PS1_PRELUDE = r"""
$env:TEMP = $env:TONA_TEST_TEMP
$env:PROCESSOR_ARCHITEW6432 = 'AMD64'
$env:TONA_RELEASE_REPO = 'example/tona'
function Invoke-WebRequest {
    param($Uri, $OutFile, [switch]$UseBasicParsing)
    Add-Content -LiteralPath $env:TONA_TEST_LOG -Value "get $Uri"
    if ($Uri -like '*SHA256SUMS') {
        Set-Content -LiteralPath $OutFile -Value ('0' * 64 + '  windows-x86_64-tona.exe')
    } else {
        $sh = '#!/bin/sh' + "`n" + 'echo "$*" >> "$TONA_TEST_LOG"' + "`n" + 'exit 3' + "`n"
        Set-Content -LiteralPath $OutFile -Value $sh -NoNewline
        [IO.File]::SetUnixFileMode($OutFile, 'UserRead,UserWrite,UserExecute')
    }
}
function Get-FileHash { param($Algorithm, $LiteralPath) [pscustomobject]@{ Hash = '0' * 64 } }
function Get-AuthenticodeSignature { param($LiteralPath) [pscustomobject]@{ Status = 'Valid' } }
"""


def _run_ps1(tmp_path: Path, call: str, version: str | None = None) -> tuple[subprocess.CompletedProcess[str], str]:
    pwsh = _pwsh()
    if pwsh is None:
        pytest.skip("PowerShell (pwsh) is not installed")
    (tmp_path / "temp").mkdir()
    log = tmp_path / "log.txt"
    log.write_text("")
    prelude = tmp_path / "prelude.ps1"
    prelude.write_text(PS1_PRELUDE, encoding="utf-8")
    env = {**os.environ, "TONA_TEST_TEMP": str(tmp_path / "temp"), "TONA_TEST_LOG": str(log)}
    if version:
        env["TONA_VERSION"] = version
    script = f". '{prelude}'; {call.replace('SCRIPT', str(INSTALL_PS1))}"
    result = subprocess.run(
        [pwsh, "-NoProfile", "-NonInteractive", "-Command", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return result, log.read_text()


def test_install_ps1_parses() -> None:
    pwsh = _pwsh()
    if pwsh is None:
        pytest.skip("PowerShell (pwsh) is not installed")
    cmd = (
        "$e = $null; [void][System.Management.Automation.Language.Parser]::ParseFile($env:PS1, [ref]$null, [ref]$e); "
        "$e.Count"
    )
    result = subprocess.run(
        [pwsh, "-NoProfile", "-Command", cmd],
        env={**os.environ, "PS1": str(INSTALL_PS1)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.stdout.strip() == "0", result.stdout + result.stderr


def test_install_ps1_file_run_passes_arguments_and_returns_the_setup_exit_code(tmp_path: Path) -> None:
    result, log = _run_ps1(tmp_path, "& 'SCRIPT' --yes; exit $LASTEXITCODE", version="v1.0.0")
    assert result.returncode == 3, result.stdout + result.stderr
    assert "releases/download/v1.0.0/windows-x86_64-tona.exe" in log
    assert "setup --yes" in log
    assert not list((tmp_path / "temp").iterdir()), "the temporary folder is removed"


def test_install_ps1_scriptblock_form_passes_arguments_and_names_the_exit_code(tmp_path: Path) -> None:
    call = "& ([scriptblock]::Create((Get-Content -Raw -LiteralPath 'SCRIPT'))) --yes"
    result, log = _run_ps1(tmp_path, call)
    assert result.returncode != 0
    assert "tona: setup exited with code 3" in result.stderr + result.stdout
    assert "releases/latest/download/windows-x86_64-tona.exe" in log
    assert "setup --yes" in log
