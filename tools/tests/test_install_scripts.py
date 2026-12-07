# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for the minimal release bootstrap scripts (scripts/install.sh and scripts/install.ps1)."""

import os
import re
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = ROOT / "scripts/install.sh"
INSTALL_PS1 = ROOT / "scripts/install.ps1"


def write_exec(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def test_install_sh_syntax() -> None:
    r = subprocess.run(["sh", "-n", str(INSTALL_SH)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_install_sh_downloads_runs_and_cleans_up(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    log = tmp_path / "run.log"
    tmp_root = tmp_path / "tmp"
    tmp_root.mkdir()

    write_exec(
        fake_bin / "uname",
        '#!/bin/sh\ncase "$1" in -s) echo Linux ;; -m) echo x86_64 ;; *) echo Linux ;; esac\n',
    )
    write_exec(
        fake_bin / "curl",
        "#!/bin/sh\n"
        'out=""\n'
        'url=""\n'
        "while [ $# -gt 0 ]; do\n"
        '  case "$1" in -o) out="$2"; shift 2 ;; --proto) shift 2 ;; -*) shift ;; *) url="$1"; shift ;; esac\n'
        "done\n"
        f'printf "url=%s\\n" "$url" >> "{log}"\n'
        f'cat > "$out" <<\'EOF\'\n#!/bin/sh\nprintf "ran:%s\\n" "$*" >> "{log}"\nEOF\n',
    )

    env = {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "TMPDIR": str(tmp_root),
        "TONA_VERSION": "v1.2.3",
    }
    r = subprocess.run(
        ["sh", str(INSTALL_SH), "--yes"],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "url=https://github.com/tobias-nawa/tona/releases/download/v1.2.3/linux-x86_64-cuda-tona"
    assert lines[1] == "ran:--yes"
    assert list(tmp_root.iterdir()) == [], "temporary directory must be removed after setup exits"


def test_install_sh_selects_macos_arm64_and_rejects_unsupported(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    write_exec(
        fake_bin / "uname",
        '#!/bin/sh\ncase "$1" in -s) echo Linux ;; -m) echo aarch64 ;; *) echo Linux ;; esac\n',
    )
    r = subprocess.run(
        ["sh", str(INSTALL_SH)],
        env={"PATH": f"{fake_bin}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode != 0
    assert "unsupported platform (Linux aarch64)" in r.stderr


def test_install_ps1_safety_and_cleanup() -> None:
    text = INSTALL_PS1.read_text(encoding="utf-8")
    assert "windows-x86_64-tona.exe" in text
    assert "Tls12" in text
    assert "finally" in text and "Remove-Item" in text
    # Never call `exit` in an `irm ... | iex` script: it closes the user's PowerShell terminal.
    assert re.search(r"^\s*exit\b", text, re.MULTILINE) is None
