# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Per-profile hardware check selection (tools/select_checks.py, select_rules.py, scripts/gpu-status.sh --profile)."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import select_checks as sc
import select_graph as sg
import select_rules as rules
from conftest import ROOT, commit_all, git, write

needs_status_shell = pytest.mark.skipif(not shutil.which("bash") or sys.platform == "darwin", reason="Linux bash")

ALL_PROFILES = ["hip-gfx1200", "cuda-sm89", "cuda-sm120", "metal-m1max"]
ALL_HW_STATUSES = [f"hw/{p}" for p in ALL_PROFILES]


def _fake_graph() -> sg.Graph:
    shared = {
        "engine/core/backend.h",
        "engine/models/qwen4/model.cpp",
        "engine/cpu/gemm.cpp",
        "engine/gguf/quant.cpp",
        "engine/base/stall.h",
        "engine/server/engine.cpp",
    }
    hip = {"engine/backends/hip/kernels/forward.hip", "engine/backends/hip/runtime/mega.h"}
    cuda = {"engine/backends/cuda/backend.cu", "engine/backends/cuda/plan.h"}
    metal = {"engine/backends/metal/runner.mm", "engine/backends/metal/kernels/decode.metal"}
    return sg.Graph(
        Path("/repo"),
        {
            "tona-hip-gen": frozenset(shared | hip),
            "tona-gen": frozenset(shared | cuda | metal),
            "tona-server": frozenset(shared | hip | cuda | metal),
            "test_hip": frozenset({"engine/backends/hip/tests/test_x.cpp"}),
            "test_models": frozenset({"engine/models/tests/test_rope.cpp"}),
        },
        frozenset({"engine/backends/hip/kernels/forward.hip"}),
        {"hip": ("test_hip", True), "models": ("test_models", True)},
    )


@pytest.fixture
def patched_graph(monkeypatch):
    monkeypatch.setattr(sg, "load", lambda build: _fake_graph())


def _plan(*paths: str) -> dict:
    return sc.plan_for([("M", p) for p in paths], Path("build")).to_dict()


@pytest.mark.parametrize(
    ("path", "backends", "profiles"),
    [
        ("engine/backends/hip/kernels/forward.hip", ["hip"], ["hip-gfx1200"]),
        ("engine/backends/hip/runtime/mega.h", ["hip"], ["hip-gfx1200"]),
        ("engine/backends/cuda/backend.cu", ["cuda"], ["cuda-sm89", "cuda-sm120"]),
        ("engine/backends/cuda/plan.h", ["cuda"], ["cuda-sm89", "cuda-sm120"]),
        ("engine/backends/metal/runner.mm", ["metal"], ["metal-m1max"]),
        ("engine/backends/metal/kernels/decode.metal", ["metal"], ["metal-m1max"]),
    ],
)
def test_backend_only_changes_select_only_that_backends_profiles(patched_graph, path, backends, profiles):
    data = _plan(path)
    assert data["backends"] == backends
    assert data["profiles"] == profiles
    assert data["hw_statuses"] == [f"hw/{p}" for p in profiles]
    assert data["counter_candidate"] is None
    assert data["shared_code"] is False


def test_multiple_backends_combine_without_counter_candidate(patched_graph):
    data = _plan("engine/backends/hip/runtime/mega.h", "engine/backends/cuda/plan.h")
    assert data["backends"] == ["hip", "cuda"]
    assert data["profiles"] == ["hip-gfx1200", "cuda-sm89", "cuda-sm120"]
    assert data["hw_statuses"] == ["hw/hip-gfx1200", "hw/cuda-sm89", "hw/cuda-sm120"]
    assert data["counter_candidate"] is None
    assert data["shared_code"] is False


@pytest.mark.parametrize(
    "path",
    [
        "engine/core/backend.h",
        "engine/models/qwen4/model.cpp",
        "engine/cpu/gemm.cpp",
        "engine/gguf/quant.cpp",
        "engine/base/stall.h",
        "engine/server/engine.cpp",
        "engine/context/compact.cpp",
        "engine/media/image.cpp",
        "engine/watermark/mark.cpp",
        "engine/backends/auto_order.txt",
        "engine/apps/tona_server.cpp",
    ],
)
def test_shared_code_selects_all_profiles_and_counter_candidate(patched_graph, path):
    data = _plan(path)
    assert data["backends"] == ["hip", "cuda", "metal"]
    assert data["profiles"] == ALL_PROFILES
    assert data["hw_statuses"] == ALL_HW_STATUSES
    assert data["counter_candidate"] == "metal-m1max"
    assert data["shared_code"] is True


def test_shared_code_paired_with_metal_picks_hip_as_counter_candidate(patched_graph):
    data = _plan("engine/core/backend.h", "engine/backends/metal/runner.mm")
    assert data["profiles"] == ALL_PROFILES
    assert data["counter_candidate"] == "hip-gfx1200"
    assert data["shared_code"] is True


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "docs/backends/README.md",
        "research/measurements/2026-12-07-final-sweep-rx9060xt.md",
        "engine/backends/hip/AGENTS.md",
        "app/internal/agent/tools.go",
        "app/web/app.css",
        "toolchain/go.toml",
        "installer/core/hw.cpp",
        "scripts/ab.py",
        "tools/select_checks.py",
        "engine/layers.toml",
        "data/modeldb/offer.json",
        "engine/backends/hip/tests/test_x.cpp",
        "engine/models/tests/test_rope.cpp",
        "engine/backends/cpu/backend.cpp",
        "engine/update/fetch.cpp",
    ],
)
def test_docs_app_tests_and_host_only_changes_need_no_hw_profiles(patched_graph, path):
    data = _plan(path)
    assert data["backends"] == []
    assert data["profiles"] == []
    assert data["hw_statuses"] == []
    assert data["counter_candidate"] is None
    assert data["shared_code"] is False


def test_trigger_files_and_changed_cmake_select_all_profiles(monkeypatch, patched_graph):
    data = _plan("toolchain/rocm-10.1.lock")
    assert data["profiles"] == ALL_PROFILES and data["hw_statuses"] == ALL_HW_STATUSES

    monkeypatch.setattr(sc, "git", lambda *args: "/repo\n")
    monkeypatch.setattr(sc.select_cmake, "changed_binaries", lambda repo, base, head: [])
    unchanged = sc.plan_for([("M", "engine/backends/hip/unit_tests.cmake")], Path("build"), ("base", "head")).to_dict()
    assert unchanged["profiles"] == [] and unchanged["hw_statuses"] == []

    # Shared and non-HIP CMake files are never suppressed by a HIP-only configure
    shared_cmake = sc.plan_for([("M", "engine/CMakeLists.txt")], Path("build"), ("base", "head")).to_dict()
    assert shared_cmake["profiles"] == ALL_PROFILES and shared_cmake["hw_statuses"] == ALL_HW_STATUSES
    cuda_cmake = sc.plan_for([("M", "engine/backends/cuda/CMakeLists.txt")], Path("build"), ("base", "head")).to_dict()
    assert cuda_cmake["profiles"] == ["cuda-sm89", "cuda-sm120"]
    metal_cmake = sc.plan_for(
        [("M", "engine/backends/metal/CMakeLists.txt")], Path("build"), ("base", "head")
    ).to_dict()
    assert metal_cmake["profiles"] == ["metal-m1max"]
    assert rules.profile_plan(
        ["engine/backends/cuda/CMakeLists.txt"], unchanged_cmake=frozenset({"engine/backends/cuda/CMakeLists.txt"})
    ).profiles == ["cuda-sm89", "cuda-sm120"]

    monkeypatch.setattr(sc.select_cmake, "changed_binaries", lambda repo, base, head: ["tona-server"])
    changed = sc.plan_for([("M", "engine/backends/hip/CMakeLists.txt")], Path("build"), ("base", "head")).to_dict()
    assert changed["profiles"] == ["hip-gfx1200"] and changed["hw_statuses"] == ["hw/hip-gfx1200"]


def test_render_prints_profiles_statuses_and_counter_candidate(patched_graph):
    shared_text = sc.render(_plan("engine/core/backend.h"), "origin/main")
    assert "profiles: hip-gfx1200, cuda-sm89, cuda-sm120, metal-m1max" in shared_text
    assert "hw statuses: hw/hip-gfx1200, hw/cuda-sm89, hw/cuda-sm120, hw/metal-m1max" in shared_text
    assert "counter-candidate: metal-m1max (shared code changed)" in shared_text

    docs_text = sc.render(_plan("docs/backends/README.md"), "origin/main")
    assert "profiles: none" in docs_text
    assert "hw statuses:" not in docs_text
    assert "counter-candidate:" not in docs_text


def test_profile_plan_works_without_a_build_graph():
    prof = rules.profile_plan(["engine/backends/cuda/backend.cu"])
    assert prof.backends == ["cuda"]
    assert prof.profiles == ["cuda-sm89", "cuda-sm120"]
    assert prof.hw_statuses == ["hw/cuda-sm89", "hw/cuda-sm120"]
    assert prof.counter_candidate is None

    for path in ("engine/context/compact.cpp", "engine/media/image.cpp", "engine/watermark/mark.cpp"):
        shared = rules.profile_plan([path])
        assert shared.shared_code is True
        assert shared.profiles == ALL_PROFILES


@pytest.fixture
def status_repo(repo):
    for name in (
        "scripts/gpu-status.sh",
        "scripts/gpu-lock.sh",
        "tools/select_checks.py",
        "tools/select_graph.py",
        "tools/select_rules.py",
        "tools/select_cmake.py",
    ):
        write(repo, name, (ROOT / name).read_text())
    for name in ("golden.sh", "golden-server.sh"):
        script = 'label="${GOLDEN_MODE:-decode}/${GOLDEN_PLAN:-gpu}/${GOLDEN_DRAFTER:-none} $(basename "$0")"\n'
        script += 'echo "$label" >>"$RAN"\n'
        write(repo, f"stub/{name}", "#!/usr/bin/env bash\n" + script)
        (repo / "stub" / name).chmod(0o755)
    commit_all(repo)
    git(repo, "checkout", "-q", "-b", "topic")
    return repo


def _run_status(repo, ran: Path, *args: str) -> subprocess.CompletedProcess:
    env = {
        "TONA_GPU_LOCK_HELD": "1",
        "PATH": "/usr/bin:/bin",
        "RAN": str(ran),
        "HOME": str(repo),
        "GPU_STATUS_GOLDEN": str(repo / "stub/golden.sh"),
        "GPU_STATUS_GOLDEN_SERVER": str(repo / "stub/golden-server.sh"),
    }
    return subprocess.run(
        ["bash", "scripts/gpu-status.sh", "--base", "main", "--build", "missing", *args],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@needs_status_shell
def test_gpu_status_profile_posts_per_profile_context_and_skips_unrelated_profiles(status_repo, tmp_path):
    write(status_repo, "engine/backends/hip/runtime/x.h", "x")
    commit_all(status_repo)

    ran_hip = tmp_path / "ran_hip"
    done_hip = _run_status(status_repo, ran_hip, "--own", "--profile", "hip-gfx1200")
    assert done_hip.returncode == 0, done_hip.stderr
    assert "Status hw/hip-gfx1200" in done_hip.stdout
    assert "context=hw/hip-gfx1200" in done_hip.stdout
    assert len(ran_hip.read_text().splitlines()) == 5

    # Experimental profile in the same backend family also runs
    ran_hip11 = tmp_path / "ran_hip11"
    done_hip11 = _run_status(status_repo, ran_hip11, "--own", "--profile", "hip-gfx1100")
    assert done_hip11.returncode == 0, done_hip11.stderr
    assert "Status hw/hip-gfx1100" in done_hip11.stdout
    assert len(ran_hip11.read_text().splitlines()) == 5

    # Unrelated backend profile skips goldens cleanly
    ran_cuda = tmp_path / "ran_cuda"
    done_cuda = _run_status(status_repo, ran_cuda, "--own", "--profile", "cuda-sm89")
    assert done_cuda.returncode == 0, done_cuda.stderr
    assert "Status hw/cuda-sm89" in done_cuda.stdout
    assert "no golden check needed for cuda-sm89; skipped 5" in done_cuda.stdout
    assert not ran_cuda.exists()


@needs_status_shell
def test_gpu_status_profile_rejects_invalid_names_and_handles_docs_only(status_repo, tmp_path):
    write(status_repo, "docs/guide.md", "hello\n")
    commit_all(status_repo)

    ran = tmp_path / "ran"
    done = _run_status(status_repo, ran, "--own", "--profile", "metal-m1max")
    assert done.returncode == 0, done.stderr
    assert "Status hw/metal-m1max" in done.stdout
    assert "C0: no golden check needed for metal-m1max; skipped 5" in done.stdout
    assert not ran.exists()

    bad = _run_status(status_repo, ran, "--own", "--profile", "../bad")
    assert bad.returncode == 2 and "invalid profile name" in bad.stderr
