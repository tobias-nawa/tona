# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""CMake diff checks of tools/select_checks.py and tools/select_cmake.py."""

from pathlib import Path

import pytest
import select_checks as sc
import select_cmake as cm
import select_graph as sg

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


def test_a_cmake_change_that_leaves_the_golden_commands_alone_needs_no_golden(fake_graph, monkeypatch):
    data = cmake_plan(monkeypatch, [], "engine/CMakeLists.txt")  # e.g. a new test target
    assert data["goldens"] == [] and data["class"] == "C1" and data["unit_all"] and not data["everything"]


def test_changed_compiler_flags_of_the_server_run_only_the_server_golden(fake_graph, monkeypatch):
    data = cmake_plan(monkeypatch, ["tona-server"], "engine/CMakeLists.txt")
    assert data["goldens"] == ["server"] and data["class"] == "C3" and not data["bit_exact"]
    data = cmake_plan(monkeypatch, ["tona-hip-gen", "tona-server"], "engine/CMakeLists.txt")
    assert data["goldens"] == ALL and data["class"] == "C5"


def test_a_configuration_error_or_missing_refs_trigger_everything(fake_graph, monkeypatch):
    def broken(repo, base, head):
        raise sg.GraphError("cmake failed")

    monkeypatch.setattr(sc.select_cmake, "changed_binaries", broken)
    monkeypatch.setattr(sc, "git", lambda *args: "/repo\n")
    assert sc.plan_for([("M", "engine/CMakeLists.txt")], Path("b"), ("a", "b")).to_dict()["goldens"] == ALL
    assert sc.plan_for([("M", "engine/CMakeLists.txt")], Path("b")).to_dict()["goldens"] == ALL


def test_select_cmake_compares_normalized_commands(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "SCRATCH", tmp_path)
    commands = {
        "base": {"tona-hip-gen": "cc -I{src}/a -o {build}/x\ncc2", "tona-server": "cc -O2 -I{src}/a"},
        "head": {"tona-hip-gen": "cc2\ncc -I{src}/a -o {build}/x", "tona-server": "cc -O3 -I{src}/a"},
    }

    def fake_configure(repo, rev, dest):
        (dest / "build").mkdir(parents=True)
        return dest / "build"

    def fake_sh(cmd, cwd):
        name, target = ("base" if "/base/" in cmd else "head"), cmd.rsplit(" ", 1)[-1]
        build = cmd.split("-C ")[1].split(" ")[0]
        return commands[name][target].format(src=str(Path(build).parent / "src"), build=build)

    monkeypatch.setattr(cm, "configure", fake_configure)
    monkeypatch.setattr(cm, "sh", fake_sh)
    assert cm.changed_binaries(tmp_path, "b", "h") == ["tona-server"]
    assert not list(tmp_path.iterdir())  # scratch directories are removed


def test_select_cmake_configures_from_the_archive(tmp_path, monkeypatch):
    seen, real_sh = [], cm.sh
    monkeypatch.setattr(cm, "sh", lambda cmd, cwd: seen.append(cmd) or "")
    build = cm.configure(tmp_path / "repo", "abc", tmp_path / "d")
    assert build == tmp_path / "d" / "build" and (tmp_path / "d/src/work").is_symlink()
    assert "git archive abc" in seen[0] and "cmake -S" in seen[1] and "toolchain/env.sh" in seen[1]
    with pytest.raises(sg.GraphError):
        real_sh("exit 3", tmp_path)
