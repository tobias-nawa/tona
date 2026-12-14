# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""CMake diff checks of tools/select_checks.py and tools/select_cmake.py."""

import re
from pathlib import Path

import pytest
import select_checks as sc
import select_cmake as cm
import select_graph as sg

ROOT = Path(__file__).resolve().parents[2]
ALL = ["gpu", "cpu plan", "prefill", "prefill dflash", "server"]


@pytest.fixture
def fake_graph(monkeypatch):
    g = sg.Graph(
        Path("/repo"),
        {"tona-server": frozenset({"engine/server/engine.cpp", "engine/server/api.h"})},
        frozenset(),
        {},
    )
    monkeypatch.setattr(sg, "load", lambda build: g)


def cmake_plan(monkeypatch, differing, *paths):
    monkeypatch.setattr(sc.select_cmake, "changed_binaries", lambda repo, base, head: differing)
    monkeypatch.setattr(sc, "git", lambda *args: "/repo\n")
    return sc.plan_for([("M", p) for p in paths], Path("build"), ("base", "head")).to_dict()


def test_a_hip_cmake_change_that_leaves_the_golden_commands_alone_needs_no_golden(fake_graph, monkeypatch):
    data = cmake_plan(monkeypatch, [], "engine/backends/hip/unit_tests.cmake")  # e.g. a new HIP unit test target
    assert data["goldens"] == [] and data["class"] == "C1" and data["unit_all"] and not data["everything"]
    assert data["profiles"] == [] and data["hw_statuses"] == []


def test_changed_compiler_flags_of_the_server_run_only_the_server_golden(fake_graph, monkeypatch):
    data = cmake_plan(monkeypatch, ["tona-server"], "engine/backends/hip/CMakeLists.txt")
    assert data["goldens"] == ["server"] and data["class"] == "C3" and not data["bit_exact"]
    assert data["profiles"] == ["hip-gfx1200"]
    data = cmake_plan(monkeypatch, ["tona-hip-gen", "tona-server"], "engine/backends/hip/CMakeLists.txt")
    assert data["goldens"] == ALL and data["class"] == "C5" and data["profiles"] == ["hip-gfx1200"]


@pytest.mark.parametrize(
    ("path", "expected_profiles"),
    [
        ("engine/backends/cuda/CMakeLists.txt", ["cuda-sm89", "cuda-sm120"]),
        ("engine/backends/metal/CMakeLists.txt", ["metal-m1max"]),
        ("engine/cmake/hardening.cmake", ["hip-gfx1200", "cuda-sm89", "cuda-sm120", "metal-m1max"]),
        ("engine/CMakeLists.txt", ["hip-gfx1200", "cuda-sm89", "cuda-sm120", "metal-m1max"]),
        ("engine/server/module.cmake", ["hip-gfx1200", "cuda-sm89", "cuda-sm120", "metal-m1max"]),
    ],
)
def test_non_hip_and_shared_cmake_changes_are_never_suppressed_by_hip_configure(
    fake_graph, monkeypatch, path, expected_profiles
):
    called = []
    monkeypatch.setattr(sc.select_cmake, "changed_binaries", lambda repo, base, head: called.append(path) or [])
    monkeypatch.setattr(sc, "git", lambda *args: "/repo\n")
    data = sc.plan_for([("M", path)], Path("build"), ("base", "head")).to_dict()
    assert not called
    assert data["class"] == "C5" and data["everything"] and data["goldens"] == ALL and data["bit_exact"]
    assert data["profiles"] == expected_profiles


def test_a_configuration_error_or_missing_refs_trigger_everything(fake_graph, monkeypatch):
    def broken(repo, base, head):
        raise sg.GraphError("cmake failed")

    monkeypatch.setattr(sc.select_cmake, "changed_binaries", broken)
    monkeypatch.setattr(sc, "git", lambda *args: "/repo\n")
    assert sc.plan_for([("M", "engine/backends/hip/CMakeLists.txt")], Path("b"), ("a", "b")).to_dict()["goldens"] == ALL
    assert sc.plan_for([("M", "engine/backends/hip/CMakeLists.txt")], Path("b")).to_dict()["goldens"] == ALL
    assert sc.plan_for([("M", "engine/CMakeLists.txt")], Path("b"), ("a", "b")).to_dict()["goldens"] == ALL


def test_select_cmake_compares_normalized_commands(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "SCRATCH", tmp_path)
    commands = {
        "base": {"tona-hip-gen": "cc -I{src}/a -o {build}/x\ncc2", "tona-server": "cc -O2 -I{src}/a"},
        "head": {"tona-hip-gen": "cc2\ncc -I{src}/a -o {build}/x", "tona-server": "cc -O3 -I{src}/a"},
    }

    def fake_configure(repo, rev, dest):
        (dest / "build").mkdir(parents=True)
        return dest / "build"

    def fake_run(cmd, cwd):
        assert cmd[0] == "ninja" and cmd[1] == "-C" and cmd[3:5] == ["-t", "commands"]
        build, target = cmd[2], cmd[5]
        name = "base" if "/base/" in build else "head"
        return commands[name][target].format(src=str(Path(build).parent / "src"), build=build)

    monkeypatch.setattr(cm, "configure", fake_configure)
    monkeypatch.setattr(cm, "run", fake_run)
    assert cm.changed_binaries(tmp_path, "b", "h") == ["tona-server"]
    assert not list(tmp_path.iterdir())  # scratch directories are removed


def test_select_cmake_configures_from_the_archive_without_shell_interpolation(tmp_path, monkeypatch):
    seen_run, seen_unpack, real_run, real_unpack = [], [], cm.run, cm._unpack_archive
    monkeypatch.setattr(cm, "_unpack_archive", lambda repo, rev, src: seen_unpack.append((repo, rev, src)))
    monkeypatch.setattr(cm, "run", lambda cmd, cwd: seen_run.append(cmd) or "")
    dest = tmp_path / "dir with space; $(touch pwn)"
    build = cm.configure(tmp_path / "repo", "abc; $(touch pwn)", dest)
    assert build == dest / "build" and (dest / "src/work").is_symlink()
    assert seen_unpack == [(tmp_path / "repo", "abc; $(touch pwn)", dest / "src")]
    assert seen_run[0][:4] == ["bash", "-c", 'source toolchain/env.sh && cmake -S "$1" -B "$2" -G Ninja "${@:3}"', "_"]
    assert seen_run[0][4:] == [str(dest / "src/engine"), str(dest / "build")]
    with pytest.raises(sg.GraphError):
        real_run(["bash", "-c", "exit 3"], tmp_path)
    with pytest.raises(sg.GraphError, match="invalid revision"):
        real_unpack(tmp_path, "--exec=touch pwn", tmp_path)


def _is_covered_by_source_dirs(rel: str) -> bool:
    return any(rel == entry or rel.startswith(entry.rstrip("/") + "/") for entry in cm.SOURCE_DIRS)


def test_source_dirs_covers_every_parent_include_across_engine_cmake():
    set_re = re.compile(r"\bset\(\s*([A-Za-z0-9_]+)\s+\$\{PROJECT_SOURCE_DIR\}/\.\./([^\s)]+)\s*\)")
    inc_re = re.compile(r"\binclude\(\s*([^\s)]+)\s*\)")
    checked_includes: list[str] = []
    cmake_files = [*sorted((ROOT / "engine").rglob("*.cmake")), ROOT / "engine/CMakeLists.txt"]
    for path in cmake_files:
        text = "\n".join(line.split("#", 1)[0] for line in path.read_text(encoding="utf-8").splitlines())
        vars_map = {m.group(1): m.group(2).rstrip("/") for m in set_re.finditer(text)}
        for m in inc_re.finditer(text):
            target = m.group(1).strip('"')
            if target.startswith("${PROJECT_SOURCE_DIR}/../"):
                rel = target.removeprefix("${PROJECT_SOURCE_DIR}/../")
                checked_includes.append(rel)
                assert _is_covered_by_source_dirs(rel), f"{path}: {rel} missing from SOURCE_DIRS"
            for var, prefix in vars_map.items():
                token = f"${{{var}}}/"
                if target.startswith(token):
                    rel = f"{prefix}/{target.removeprefix(token)}"
                    checked_includes.append(rel)
                    assert _is_covered_by_source_dirs(rel), f"{path}: {rel} missing from SOURCE_DIRS"
    assert "installer/core.cmake" in checked_includes
    assert "installer/setup.cmake" in checked_includes


def test_unpack_archive_on_head_produces_all_configure_inputs(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    cm._unpack_archive(ROOT, "HEAD", src)
    required = (
        "engine/CMakeLists.txt",
        "installer/core.cmake",
        "installer/setup.cmake",
        "bench/corpus/python-stdlib-3.14.txt",
        "toolchain/models.toml",
        "data/modeldb/offer.json",
        "docs/brand/tona-mark.svg",
        "tools/gen_installer_data.py",
        "tools/gen_offer_data.py",
        "tools/gen_app_icons.py",
    )
    for rel in required:
        assert (src / rel).is_file(), f"missing unpacked configure input: {rel}"


def test_configure_reuses_cached_fetchcontent_dirs_when_present(tmp_path, monkeypatch):
    seen_run: list[list[str]] = []
    monkeypatch.setattr(cm, "_unpack_archive", lambda repo, rev, src: None)
    monkeypatch.setattr(cm, "run", lambda cmd, cwd: seen_run.append(cmd) or "")
    repo = tmp_path / "repo"
    ftxui = repo / "work/build/engine/_deps/ftxui-src"
    opus = repo / "work/build/engine/_deps/opus-src"
    ftxui.mkdir(parents=True)
    opus.mkdir(parents=True)
    dest = tmp_path / "out"
    cm.configure(repo, "HEAD", dest)
    assert seen_run[0][4:] == [
        str(dest / "src/engine"),
        str(dest / "build"),
        f"-DFETCHCONTENT_SOURCE_DIR_FTXUI={ftxui}",
        f"-DFETCHCONTENT_SOURCE_DIR_OPUS={opus}",
    ]
