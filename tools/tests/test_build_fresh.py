# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/build-fresh.sh: a golden check refuses a build that is older than what it is built from. No GPU.

The cases that need ninja's graph use a tiny real CMake/ninja project and are skipped without cmake, ninja and a C++
compiler.
"""

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/build-fresh.sh"
needs_toolchain = pytest.mark.skipif(
    not (shutil.which("cmake") and shutil.which("ninja") and (shutil.which("c++") or shutil.which("g++"))),
    reason="needs cmake, ninja and a C++ compiler to build the small project",
)


def run(build: Path, *binaries: str):
    return subprocess.run([str(SCRIPT), str(build), *binaries], capture_output=True, text=True, check=False)


def bump(path: Path):
    """Make the file newer than everything built so far, whatever the clock resolution. Based on the clock, not on the
    file: when the fixture build takes longer than 10 s (a loaded or paused machine), the binary ends up newer than the
    old file time plus 10 s and the bumped file would not count as newer."""
    later = max(path.stat().st_mtime, time.time()) + 10
    os.utime(path, (later, later))


@pytest.fixture
def project(tmp_path):
    src = tmp_path / "src"
    (src / "tests").mkdir(parents=True)
    (src / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\nproject(p CXX)\nadd_executable(tool main.cpp)\n"
    )
    (src / "main.cpp").write_text('#include "util.h"\nint main() { return util(); }\n')
    (src / "util.h").write_text("inline int util() { return 0; }\n")
    (src / "tests/unrelated.cpp").write_text("int unrelated() { return 1; }\n")  # in no target
    build = tmp_path / "build"
    subprocess.run(["cmake", "-S", str(src), "-B", str(build), "-G", "Ninja"], check=True, capture_output=True)
    subprocess.run(["ninja", "-C", str(build)], check=True, capture_output=True)
    return src, build


@needs_toolchain
def test_a_fresh_build_passes(project):
    assert run(project[1], "tool").returncode == 0


@needs_toolchain
def test_a_file_outside_the_dependency_graph_does_not_make_it_stale(project):
    src, build = project
    bump(src / "tests/unrelated.cpp")
    assert run(build, "tool").returncode == 0


@needs_toolchain
@pytest.mark.parametrize("name", ["main.cpp", "util.h", "CMakeLists.txt"])
def test_a_source_header_or_cmake_file_newer_than_the_binary_is_exit_2(project, name):
    src, build = project
    bump(src / name)
    result = run(build, "tool")
    assert result.returncode == 2
    assert "stale" in result.stderr and name in result.stderr


@needs_toolchain
def test_a_cmake_file_the_build_does_not_read_does_not_make_it_stale(project):
    src, build = project
    (src / "off").mkdir()
    (src / "off/CMakeLists.txt").write_text("add_executable(never never.cpp)\n")  # no add_subdirectory reads it
    (src / "off/other.cmake").write_text("\n")
    bump(src / "off/CMakeLists.txt")
    bump(src / "off/other.cmake")
    assert run(build, "tool").returncode == 0


@needs_toolchain
def test_a_cmake_module_the_build_includes_is_exit_2_when_newer(project):
    src, build = project
    (src / "CMakeLists.txt").write_text((src / "CMakeLists.txt").read_text() + "include(extra.cmake)\n")
    (src / "extra.cmake").write_text("\n")
    subprocess.run(["cmake", "-S", str(src), "-B", str(build)], check=True, capture_output=True)
    subprocess.run(["ninja", "-C", str(build)], check=True, capture_output=True)
    bump(build / "tool")  # the CMakeLists.txt edit above did not change the program: count it as built after it
    assert run(build, "tool").returncode == 0
    later = (build / "tool").stat().st_mtime + 10
    os.utime(src / "extra.cmake", (later, later))
    result = run(build, "tool")
    assert result.returncode == 2 and "extra.cmake" in result.stderr


@needs_toolchain
def test_a_cmake_change_that_was_configured_but_relinked_nothing_passes(project):
    src, build = project
    (src / "extra.cmake").write_text("\n")
    (src / "CMakeLists.txt").write_text((src / "CMakeLists.txt").read_text() + "include(extra.cmake)\n")
    bump(src / "extra.cmake")
    bump(src / "CMakeLists.txt")
    subprocess.run(["cmake", "-S", str(src), "-B", str(build)], check=True, capture_output=True)
    bump(build / "build.ninja")  # the configure ran after the edit, whatever the clock resolution
    assert run(build, "tool").returncode == 0


@needs_toolchain
def test_a_cmake_change_after_the_last_configure_is_exit_2(project):
    src, build = project
    (src / "extra.cmake").write_text("\n")
    (src / "CMakeLists.txt").write_text((src / "CMakeLists.txt").read_text() + "include(extra.cmake)\n")
    subprocess.run(["cmake", "-S", str(src), "-B", str(build)], check=True, capture_output=True)
    bump(build / "build.ninja")
    bump(build / "tool")
    later = (build / "build.ninja").stat().st_mtime + 10  # newer than the configure and the binary
    os.utime(src / "extra.cmake", (later, later))
    result = run(build, "tool")
    assert result.returncode == 2 and "extra.cmake" in result.stderr


@needs_toolchain
def test_a_binary_ninja_does_not_know_is_exit_2(project):
    _src, build = project
    shutil.copy(build / "tool", build / "other")
    assert run(build, "other").returncode == 2


@needs_toolchain
def test_a_missing_binary_is_exit_2(project):
    result = run(project[1], "nothing")
    assert result.returncode == 2 and "missing" in result.stderr


def test_a_directory_without_cmake_cache_is_exit_2(tmp_path):
    result = run(tmp_path, "tool")
    assert result.returncode == 2 and "CMakeCache" in result.stderr


def test_sources_that_are_gone_are_exit_2(tmp_path):
    (tmp_path / "CMakeCache.txt").write_text("CMAKE_HOME_DIRECTORY:INTERNAL=/nonexistent/engine\n")
    assert run(tmp_path, "tool").returncode == 2
