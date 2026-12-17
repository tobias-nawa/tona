# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""A release build never trusts the throw-away key of the end-to-end test: CMake refuses the test options together with
TONA_RELEASE (engine/CMakeLists.txt), and tools/e2e_cpu.py is the only place that sets them."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
needs_cmake = pytest.mark.skipif(shutil.which("cmake") is None, reason="cmake is not installed")


def configure(tmp_path: Path, *options: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["cmake", "-S", str(ROOT / "engine"), "-B", str(tmp_path / "b"), *options],
        capture_output=True, text=True, check=False,
    )  # fmt: skip


@needs_cmake
@pytest.mark.parametrize("option", ["-DTONA_E2E_PUBLIC_KEY=RWQtest", "-DTONA_E2E_MODELS=/some/models.toml"])
def test_release_refuses_the_test_options(tmp_path: Path, option: str) -> None:
    r = configure(tmp_path, "-DTONA_RELEASE=ON", option)
    assert r.returncode != 0
    assert "never for TONA_RELEASE" in r.stderr


def test_the_options_are_set_nowhere_else() -> None:
    users = [
        p.relative_to(ROOT).as_posix()
        for p in ROOT.rglob("*")
        if p.suffix in {".yml", ".yaml", ".sh", ".py", ".cmake", ".txt", ".just"} or p.name in {"justfile", "Justfile"}
        if not ({"work", ".git", ".claude"} & set(p.relative_to(ROOT).parts)) and p.is_file()
        if "TONA_E2E_PUBLIC_KEY=" in p.read_text(errors="ignore")
    ]
    allowed = {
        "tools/e2e_cpu.py",
        "tools/tests/test_e2e_cpu.py",
        "tools/tests/test_e2e_guard.py",
        "engine/CMakeLists.txt",
        "scripts/test-install-container.sh",
    }
    assert set(users) <= allowed, users


@needs_cmake
@pytest.mark.parametrize("option", ["-DTONA_E2E_PUBLIC_KEY=RWQtest", "-DTONA_E2E_MODELS=/some/models.toml"])
def test_installer_project_refuses_the_test_options(tmp_path: Path, option: str) -> None:
    r = subprocess.run(
        ["cmake", "-S", str(ROOT / "installer"), "-B", str(tmp_path / "i"), option],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert r.returncode != 0
    assert "not for this project" in r.stderr


@pytest.mark.skipif(shutil.which("c++") is None, reason="no c++ compiler")
def test_keys_refuse_the_test_key_in_a_release_compilation(tmp_path: Path) -> None:
    cmd = ["c++", "-std=c++20", "-fsyntax-only", "-I", str(ROOT / "engine"), str(ROOT / "engine/update/keys.cpp")]
    key = '-DTONA_E2E_PUBLIC_KEY="RWQtest"'
    assert subprocess.run([*cmd, key], capture_output=True, check=False).returncode == 0
    both = subprocess.run([*cmd, key, "-DTONA_RELEASE_BUILD=1"], capture_output=True, text=True, check=False)
    assert both.returncode != 0
    assert "must not be built into a release program" in both.stderr
    assert subprocess.run([*cmd, "-DTONA_RELEASE_BUILD=1"], capture_output=True, check=False).returncode == 0
