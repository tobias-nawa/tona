# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for the local developer source installer (scripts/install-local.sh)."""

import hashlib
import os
import stat
import subprocess
from pathlib import Path

import pytest
from conftest import ROOT

SCRIPT = ROOT / "scripts/install-local.sh"


def write_exec(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def stage_fake_work(tmp_path: Path, version_tag: str = "v1") -> Path:
    work = tmp_path / "work"
    write_exec(work / "build/engine/tona", f"#!/bin/sh\necho tona-{version_tag}\n")
    write_exec(work / "build/engine/tona-server", f"#!/bin/sh\necho server-{version_tag}\n")
    write_exec(work / "build/app/tona-app", f"#!/bin/sh\necho app-{version_tag}\n")
    write_exec(work / "build/app/tona-agent", f"#!/bin/sh\necho agent-{version_tag}\n")
    write_exec(work / "build/parse/tona-parse", f"#!/bin/sh\necho parse-{version_tag}\n")
    (work / "build/parse/libpdfium.so").write_bytes(b"fake-pdfium-" + version_tag.encode())

    fake_rocm = tmp_path / "fake-rocm"
    (fake_rocm / "lib").mkdir(parents=True, exist_ok=True)
    (fake_rocm / "lib/libamdhip64.so").write_bytes(b"fake-hip")
    write_exec(
        work / "rocm-10.1/bin/hipconfig",
        f'#!/bin/sh\nif [ "$1" = "--rocmpath" ]; then printf "%s\\n" "{fake_rocm}"; fi\n',
    )
    return work


def run_install(
    tmp_path: Path,
    args: list[str],
    work: Path | None = None,
    user_input: str | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    install_dir = tmp_path / "share/tona"
    bin_dir = tmp_path / "bin"
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path / "home"),
        "TONA_INSTALL_DIR": str(install_dir),
        "TONA_BIN_DIR": str(bin_dir),
        "TONA_WORK_DIR": str(work if work is not None else tmp_path / "work"),
    }
    proc = subprocess.run(
        ["bash", str(SCRIPT), *args],
        env=env,
        input=user_input,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc, install_dir, bin_dir


def test_install_local_syntax() -> None:
    proc = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("reply", ["n\n", "N\n", "no\n", "nope\n", ""])
def test_prompt_decline_or_eof_aborts_cleanly(tmp_path: Path, reply: str) -> None:
    work = stage_fake_work(tmp_path)
    proc, install_dir, bin_dir = run_install(tmp_path, ["--no-build"], work=work, user_input=reply)
    assert proc.returncode == 1
    assert "Warning: local source installation (unverified developer build)." in proc.stderr
    assert "Agree? [Y/n]" in proc.stderr
    assert not install_dir.exists()
    assert not bin_dir.exists()


@pytest.mark.parametrize("reply", ["\n", "y\n", "Y\n", "yes\n"])
def test_prompt_accept_proceeds(tmp_path: Path, reply: str) -> None:
    work = stage_fake_work(tmp_path)
    proc, install_dir, bin_dir = run_install(tmp_path, ["--no-build"], work=work, user_input=reply)
    assert proc.returncode == 0, proc.stderr
    assert "Agree? [Y/n]" in proc.stderr
    assert (install_dir / "current").is_symlink()
    assert os.readlink(install_dir / "current") == "versions/dev"
    assert (bin_dir / "tona").is_symlink()


def test_yes_flag_installs_complete_release_layout(tmp_path: Path) -> None:
    work = stage_fake_work(tmp_path)
    proc, install_dir, bin_dir = run_install(tmp_path, ["--yes", "--no-build"], work=work)
    assert proc.returncode == 0, proc.stderr
    assert "Warning: local source installation (unverified developer build)." in proc.stderr

    assert stat.S_IMODE(install_dir.stat().st_mode) == 0o700

    dev_dir = install_dir / "versions/dev"
    dev_bin = dev_dir / "bin"
    for exe in ("tona", "tona-server", "tona-app", "tona-agent", "tona-parse"):
        path = dev_bin / exe
        assert path.is_file(), f"missing {exe}"
        assert stat.S_IMODE(path.stat().st_mode) == 0o755

    for lib in ("libpdfium.so",):
        path = dev_bin / lib
        assert path.is_file(), f"missing {lib}"
        assert stat.S_IMODE(path.stat().st_mode) == 0o644

    lock12 = hashlib.sha256((ROOT / "toolchain/rocm-10.1.lock").read_bytes()).hexdigest()[:12]
    assert os.readlink(dev_dir / "lib") == f"../../runtime/rocm-{lock12}"
    rt_link = install_dir / f"runtime/rocm-{lock12}"
    assert rt_link.is_symlink()
    assert (dev_dir / "lib/libamdhip64.so").is_file()

    assert os.readlink(install_dir / "current") == "versions/dev"
    for cmd in ("tona", "tona-app", "tona-agent"):
        link = bin_dir / cmd
        assert link.is_symlink(), f"missing bin symlink {cmd}"
        assert os.readlink(link) == str(install_dir / "current/bin" / cmd)

    for lic_path in (dev_dir / "tona-LICENSES.txt", dev_bin / "tona-LICENSES.txt"):
        assert lic_path.is_file()
        assert stat.S_IMODE(lic_path.stat().st_mode) == 0o644
        lic_text = lic_path.read_text(encoding="utf-8")
        assert "The Go Authors" in lic_text
        assert "The PDFium Authors" in lic_text
        assert "transcribe.cpp" not in lic_text

    for hint in ("tona setup", "tona doctor", "tona uninstall"):
        assert hint in proc.stdout


def test_reinstall_replaces_dev_version_without_leftover_temps(tmp_path: Path) -> None:
    work = stage_fake_work(tmp_path, version_tag="v1")
    proc1, install_dir, _ = run_install(tmp_path, ["--yes", "--no-build"], work=work)
    assert proc1.returncode == 0, proc1.stderr
    assert "tona-v1" in (install_dir / "current/bin/tona").read_text(encoding="utf-8")

    stage_fake_work(tmp_path, version_tag="v2")
    proc2, _, _ = run_install(tmp_path, ["--yes", "--no-build"], work=work)
    assert proc2.returncode == 0, proc2.stderr
    assert "tona-v2" in (install_dir / "current/bin/tona").read_text(encoding="utf-8")
    assert os.readlink(install_dir / "current") == "versions/dev"
    leftovers = [p.name for p in (install_dir / "versions").iterdir() if p.name != "dev"]
    assert leftovers == []


def test_dry_run_makes_no_changes(tmp_path: Path) -> None:
    proc, install_dir, bin_dir = run_install(tmp_path, ["--yes", "--dry-run"])
    assert proc.returncode == 0, proc.stderr
    assert "dry-run:" in proc.stdout
    assert not install_dir.exists()
    assert not bin_dir.exists()


def test_dry_run_darwin_includes_parse(tmp_path: Path) -> None:
    fake_bin = tmp_path / "fake-bin"
    write_exec(fake_bin / "uname", "#!/bin/sh\necho Darwin\n")
    env = {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "HOME": str(tmp_path / "home"),
        "TONA_INSTALL_DIR": str(tmp_path / "share/tona"),
        "TONA_BIN_DIR": str(tmp_path / "bin"),
        "TONA_WORK_DIR": str(tmp_path / "work"),
    }
    proc = subprocess.run(
        ["bash", str(SCRIPT), "--yes", "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "just parse" in proc.stdout


def test_missing_engine_binaries_fails(tmp_path: Path) -> None:
    empty_work = tmp_path / "empty-work"
    empty_work.mkdir()
    proc, install_dir, _ = run_install(tmp_path, ["--yes", "--no-build"], work=empty_work)
    assert proc.returncode == 1
    assert "missing" in proc.stderr
    assert not (install_dir / "current").exists()
