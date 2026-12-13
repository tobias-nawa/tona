# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""select_checks coverage for CUDA (.cu/.cuh) and Metal (.mm/.metal) sources and targets."""

from pathlib import Path

import select_checks as sc
import select_graph as sg


def test_cuda_and_metal_sources_and_device_files_are_detected(monkeypatch) -> None:
    cu = "engine/backends/cuda/backend.cu"
    metal = "engine/backends/metal/kernels/decode.metal"
    mm = "engine/backends/metal/runner.mm"
    g = sg.Graph(
        Path("/repo"),
        {"tona-server": frozenset({cu, metal, mm}), "tona-gen": frozenset({cu, mm})},
        frozenset(),
        {},
    )
    monkeypatch.setattr(sg, "load", lambda build: g)

    def plan(path: str, status: str = "M") -> dict:
        return sc.plan_for([(status, path)], Path("build")).to_dict()

    assert plan(cu)["class"] == "C5" and plan(cu)["bit_exact"]
    assert plan(metal)["class"] == "C5" and plan(metal)["bit_exact"]
    assert plan(mm)["class"] == "C3" and plan(mm)["bit_exact"]
    for new_file in (
        "engine/backends/cuda/new.cu",
        "engine/backends/cuda/new.cuh",
        "engine/backends/metal/new.mm",
        "engine/backends/metal/kernels/new.metal",
    ):
        assert plan(new_file, status="A")["class"] == "C1"

    monkeypatch.setattr(sc, "git", lambda *args: "/repo\n")
    for target in ("tona-gen", "tona-cuda-bench"):
        monkeypatch.setattr(sc.select_cmake, "changed_binaries", lambda repo, base, head, t=target: [t])
        data = sc.plan_for([("M", "engine/backends/hip/CMakeLists.txt")], Path("build"), ("base", "head")).to_dict()
        assert data["class"] == "C5" and data["bit_exact"]
