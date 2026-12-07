# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Verify engine/CMakeLists.txt defaults x86 Linux builds to portable x86-64-v3 (no znver5 SIGILL)."""

import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import ROOT


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine() not in ("x86_64", "AMD64") or not shutil.which("cmake"),
    reason="Linux x86-64 CMake configure check",
)
def test_default_x86_configure_uses_portable_v3(tmp_path: Path) -> None:
    build = tmp_path / "build"
    res = subprocess.run(
        [
            "cmake",
            "-S",
            str(ROOT / "engine"),
            "-B",
            str(build),
            "-G",
            "Ninja",
            "-DTONA_MODEL=/nonexistent/model.gguf",
            "-DTONA_LLAMACPP_BUILD=/nonexistent",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
    assert "TONA_PORTABLE_X86:BOOL=ON" in cache
    commands = json.loads((build / "compile_commands.json").read_text(encoding="utf-8"))
    host_cmds = [c["command"] for c in commands if c["file"].endswith("base/progress.cpp")]
    assert host_cmds, "expected base/progress.cpp in compile_commands.json"
    assert "-march=x86-64-v3" in host_cmds[0]
    assert "-mtune=generic" in host_cmds[0]
    assert "-march=znver5" not in host_cmds[0]
