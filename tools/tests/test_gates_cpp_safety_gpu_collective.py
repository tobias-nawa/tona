# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for Rule 10 (lane-divergent GPU SIMD/warp collectives) and .metal coverage in cpp_safety."""

import re

import cpp_safety as gate
import cpp_safety_gpu as gpu_gate
import cpp_safety_gpu_collective as coll_gate
import pytest
from common import repo_root
from conftest import commit_all, write

MAMBA2_SSD_REL = "engine/backends/metal/kernels/models/mamba2_ssd.metal"
KOLIBRI_METAL_REL = "engine/backends/metal/kernels/models/kolibri.metal"

ALL_COLLECTIVES = (
    "simd_broadcast(v, 0u)",
    "simd_broadcast_first(v)",
    "simd_shuffle(v, 0u)",
    "simd_shuffle_down(v, 1u)",
    "simd_shuffle_up(v, 1u)",
    "simd_shuffle_xor(v, 1u)",
    "simd_prefix_inclusive_sum(v)",
    "simd_prefix_exclusive_sum(v)",
    "simd_sum(v)",
    "simd_max(v)",
    "simd_min(v)",
    "simd_any(v > 0)",
    "simd_all(v > 0)",
    "__shfl(v, 0)",
    "__shfl_down(v, 1)",
    "__shfl_up(v, 1)",
    "__shfl_xor(v, 1)",
    "__shfl_sync(0xffffffffu, v, 0)",
    "__shfl_down_sync(0xffffffffu, v, 1)",
    "__shfl_up_sync(0xffffffffu, v, 1)",
    "__shfl_xor_sync(0xffffffffu, v, 1)",
)


def test_rule10_passes_live_metal_files():
    root = repo_root()
    for rel in (MAMBA2_SSD_REL, KOLIBRI_METAL_REL):
        src = (root / rel).read_text(encoding="utf-8")
        assert gate.check_file(rel, src) == [], f"unexpected Rule 10 violation in live {rel}"


def test_rule10_flags_mutated_live_mamba2_ssd_and_kolibri_metal():
    root = repo_root()

    mamba_src = (root / MAMBA2_SSD_REL).read_text(encoding="utf-8")
    mamba_fixed = (
        "            const float chunk_decay = exp(simd_broadcast(cs, 15u));\n"
        "            if (lane < 16u) tg_dt[lane] = dt, tg_cs[lane] = cs, tg_exp_cs[lane] = exp(cs);\n"
        "            if (lane < 8u) tg_diag[lane * 9u] = chunk_decay;\n"
    )
    mamba_buggy = (
        "            if (lane < 16u) tg_dt[lane] = dt, tg_cs[lane] = cs, tg_exp_cs[lane] = exp(cs);\n"
        "            if (lane < 8u) tg_diag[lane * 9u] = exp(simd_broadcast(cs, 15u));\n"
    )
    assert mamba_fixed in mamba_src
    mamba_problems = gate.check_file(MAMBA2_SSD_REL, mamba_src.replace(mamba_fixed, mamba_buggy, 1))
    assert len(mamba_problems) == 1
    assert "'simd_broadcast'" in mamba_problems[0]

    kolibri_src = (root / KOLIBRI_METAL_REL).read_text(encoding="utf-8")
    kolibri_fixed = "        const uint ex = simd_prefix_exclusive_sum(lane < 8u ? sg_tot[lane] : 0u);\n"
    kolibri_buggy = "        const uint ex = lane < 8u ? simd_prefix_exclusive_sum(sg_tot[lane]) : 0u;\n"
    assert kolibri_fixed in kolibri_src
    kolibri_problems = gate.check_file(KOLIBRI_METAL_REL, kolibri_src.replace(kolibri_fixed, kolibri_buggy, 1))
    assert len(kolibri_problems) == 1
    assert "'simd_prefix_exclusive_sum'" in kolibri_problems[0]


@pytest.mark.parametrize(
    ("rel", "src", "expected_name"),
    [
        (
            "engine/backends/metal/kernels/synth.metal",
            "kernel void k(uint lane [[thread_index_in_simdgroup]], float cs, threadgroup float* tg_diag) {\n"
            "    if (lane < 8u) tg_diag[lane * 9u] = exp(simd_broadcast(cs, 15u));\n"
            "}\n",
            "simd_broadcast",
        ),
        (
            "engine/backends/metal/kernels/synth.metal",
            "kernel void k(uint lane [[thread_index_in_simdgroup]], float cs, threadgroup float* tg_diag) {\n"
            "    if (lane < 8u) {\n"
            "        const float d = exp(simd_broadcast(cs, 15u));\n"
            "        tg_diag[lane * 9u] = d;\n"
            "    }\n"
            "}\n",
            "simd_broadcast",
        ),
        (
            "engine/backends/cuda/kernels/synth.cu",
            "__device__ float f(int lane_id, float v) {\n"
            "    if (lane_id <= 7) {\n"
            "        v += __shfl_down_sync(0xffffffffu, v, 1);\n"
            "    }\n"
            "    return v;\n"
            "}\n",
            "__shfl_down_sync",
        ),
        (
            "engine/backends/hip/kernels/synth.hip",
            "__device__ float f(int tid, float v) {\n    if (tid == 0) v = __shfl_xor(v, 1);\n    return v;\n}\n",
            "__shfl_xor",
        ),
        (
            "engine/backends/cuda/kernels/synth.h",
            "__device__ float f(float v) {\n"
            "    if (threadIdx.x < 16) {\n"
            "        return __shfl_sync(0xffffffffu, v, 0);\n"
            "    }\n"
            "    return 0.0f;\n"
            "}\n",
            "__shfl_sync",
        ),
        (
            "engine/backends/hip/kernels/synth.hpp",
            "__device__ float f(int sg, int lane, float v) {\n"
            "    if (sg == 0 && (lane < 0x10u)) {\n"
            "        return __shfl_up(v, 1);\n"
            "    }\n"
            "    return 0.0f;\n"
            "}\n",
            "__shfl_up",
        ),
        (
            "engine/backends/metal/kernels/synth.metal",
            "static inline uint f(threadgroup uint* sg_tot, uint lane) {\n"
            "    return lane < 8u ? simd_prefix_exclusive_sum(sg_tot[lane]) : 0u;\n"
            "}\n",
            "simd_prefix_exclusive_sum",
        ),
        (
            "engine/backends/metal/kernels/synth.metal",
            "static inline uint f(threadgroup uint* sg_tot, uint lane) {\n"
            "    const uint x = (lane < 8u) ? 0u : simd_prefix_exclusive_sum(sg_tot[lane]);\n"
            "    return x;\n"
            "}\n",
            "simd_prefix_exclusive_sum",
        ),
        (
            "engine/backends/metal/kernels/synth.metal",
            "static inline float f(uint lane, float v) {\n"
            "    if (lane == 0u) {\n"
            "        v = 1.0f;\n"
            "    } else {\n"
            "        v = simd_sum(v);\n"
            "    }\n"
            "    return v;\n"
            "}\n",
            "simd_sum",
        ),
        (
            "engine/backends/metal/kernels/synth.metal",
            "static inline float f(uint lane, float v) {\n"
            "    if (8u > lane)\n"
            "        for (uint i = 0; i < 4u; ++i) v += simd_max(v);\n"
            "    return v;\n"
            "}\n",
            "simd_max",
        ),
        (
            "engine/backends/metal/kernels/synth.metal",
            "static inline float f(uint lane, float v) {\n"
            "    return simd_broadcast(lane < 8u ? simd_sum(v) : 0.0f, 0u);\n"
            "}\n",
            "simd_sum",
        ),
    ],
)
def test_rule10_flags_divergent_collectives(rel, src, expected_name):
    problems = gate.check_file(rel, src)
    assert len(problems) == 1, f"expected 1 violation for {rel}, got: {problems}"
    assert f"'{expected_name}'" in problems[0]


@pytest.mark.parametrize("call", ALL_COLLECTIVES)
def test_rule10_recognizes_every_collective_intrinsic(call):
    src = (
        f"static inline float f(uint lane, float v) {{\n"
        f"    if (lane < 8u) return (float){call};\n"
        f"    return 0.0f;\n"
        f"}}\n"
    )
    problems = gate.check_file("engine/backends/metal/kernels/synth.metal", src)
    assert len(problems) == 1, f"expected violation for {call}, got: {problems}"
    assert f"'{call.split('(', 1)[0]}'" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        (
            "engine/backends/metal/kernels/synth.metal",
            "kernel void ok_hoisted(uint lane [[thread_index_in_simdgroup]], float cs, threadgroup float* tg_diag) {\n"
            "    const float chunk_decay = exp(simd_broadcast(cs, 15u));\n"
            "    if (lane < 8u) tg_diag[lane * 9u] = chunk_decay;\n"
            "}\n",
        ),
        (
            "engine/backends/metal/kernels/synth.metal",
            "static inline uint ok_arg_ternary(threadgroup uint* sg_tot, uint lane) {\n"
            "    const uint ex = simd_prefix_exclusive_sum(lane < 8u ? sg_tot[lane] : 0u);\n"
            "    return lane < 8u ? ex : 0u;\n"
            "}\n",
        ),
        (
            "engine/backends/hip/kernels/synth.hip",
            "__device__ float ok_full_warp(int tid, float v) {\n"
            "    if (tid < 32) {\n"
            "        v += __shfl_xor(v, 1);\n"
            "    }\n"
            "    if (tid < 64) v += __shfl_down(v, 1);\n"
            "    return tid < 32 ? __shfl_up(v, 1) : 0.0f;\n"
            "}\n",
        ),
        (
            "engine/backends/metal/kernels/synth.metal",
            "static inline float ok_comments_and_strings(uint lane, float v) {\n"
            "    // if (lane < 8u) return simd_broadcast(v, 15u);\n"
            "    /* lane < 8u ? simd_prefix_exclusive_sum(v) : 0u */\n"
            '    const char* msg = "if (lane < 8u) { simd_sum(v); }";\n'
            "    return msg ? v : 0.0f;\n"
            "}\n",
        ),
        (
            "engine/backends/metal/kernels/synth.metal",
            "static inline float ok_comma_and_nested_ternary(uint lane, bool a, float v) {\n"
            "    float x = lane < 8u ? v : 0.0f, y = simd_sum(x);\n"
            "    float z = a ? (lane < 8u ? v : 0.0f) : simd_sum(y);\n"
            "    float w = a ? lane < 8u ? v : 0.0f : simd_sum(z);\n"
            "    return w;\n"
            "}\n",
        ),
        (
            "engine/backends/cuda/kernels/synth.cu",
            "__device__ float ok_or_and_preproc(int lane, bool uniform_flag, float v) {\n"
            "#if (lane < 8)\n"
            "    v = __shfl_xor_sync(0xffffffffu, v, 1);\n"
            "#endif\n"
            "    if (lane < 8 || uniform_flag) v = __shfl_xor_sync(0xffffffffu, v, 1);\n"
            "    return v;\n"
            "}\n",
        ),
        (
            "engine/core/synth.h",
            "float ignored_non_backend(int lane, float v) {\n"
            "    if (lane < 8) return simd_sum(v);\n"
            "    return 0.0f;\n"
            "}\n",
        ),
        (
            "engine/backends/metal/tests/test_synth.metal",
            "float ignored_test(uint lane, float v) {\n    if (lane < 8u) return simd_sum(v);\n    return 0.0f;\n}\n",
        ),
        (
            "engine/backends/metal/runner.mm",
            "float ignored_mm(uint lane, float v) {\n    if (lane < 8u) return simd_sum(v);\n    return 0.0f;\n}\n",
        ),
    ],
)
def test_rule10_allows_safe_patterns_and_other_scopes(rel, src):
    assert gate.check_file(rel, src) == []


def test_pre_commit_cpp_safety_hook_covers_metal():
    cfg = (repo_root() / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    m = re.search(r"- id: cpp-safety\n((?:[ \t]+.*\n)+)", cfg)
    assert m, "cpp-safety hook not found in .pre-commit-config.yaml"
    files_m = re.search(r"^\s+files:\s*(.+)$", m.group(1), re.MULTILINE)
    assert files_m, "cpp-safety hook missing files regex"
    files_re = re.compile(files_m.group(1).strip())

    for path in (
        MAMBA2_SSD_REL,
        KOLIBRI_METAL_REL,
        "engine/backends/cuda/kernels/ops.h",
        "engine/backends/hip/kernels/ops.hip",
    ):
        assert files_re.search(path), f"cpp-safety files regex missed {path}"
    assert ".metal" in gate.SCAN_SUFFIXES


def test_main_discovers_and_checks_metal_files(repo, monkeypatch, capsys):
    monkeypatch.chdir(repo)
    write(
        repo,
        "engine/backends/metal/kernels/bad.metal",
        "kernel void k(uint lane [[thread_index_in_simdgroup]], float cs, threadgroup float* tg) {\n"
        "    if (lane < 8u) tg[lane] = simd_broadcast(cs, 15u);\n"
        "}\n",
    )
    commit_all(repo)
    assert gate.main([]) == 1
    assert "simd_broadcast" in capsys.readouterr().err


def test_rule10_helper_edge_cases():
    rel = "engine/backends/metal/kernels/synth.metal"
    assert gpu_gate.check_gpu_divergent_collective("engine/core/x.h", "if (lane < 8) simd_sum(v);") == []
    assert coll_gate.check_gpu_divergent_collective(rel, "int simd_var = 0;") == []
    assert coll_gate.check_gpu_divergent_collective(rel, "float x = simd_sum(v);") == []
    assert coll_gate._match_delim("((", 0, "(", ")") == -1
    assert coll_gate._split_top_op("a[0] && b", "&&") == ["a[0] ", " b"]
    assert coll_gate._subwarp_lane_guard("") is None
    assert coll_gate._scan_stmt_end("   ", 0) == 3
    assert coll_gate._scan_stmt_end("if (a", 0) == 5
    assert coll_gate._scan_stmt_end("x = f(a[0]) }", 0) == 12
    assert coll_gate._scan_stmt_end("x = 1", 0) == 5
    assert coll_gate._if_guard_spans("if (lane < 8") == []
    assert coll_gate._ternary_cond("x = a[0] ? 1 : 2", 9) == "a[0]"
    assert coll_gate._ternary_cond("case ns::k: lane < 8 ? 1 : 2", 21) == "lane < 8"
    assert coll_gate._ternary_cond("f(lane < 8 ? 1 : 2)", 11) == "lane < 8"
    assert coll_gate._ternary_colon("lane < 8 ? f(a) ) : 0", 9) == -1
    assert coll_gate._ternary_colon("lane < 8 ? a; : 0", 9) == -1
    assert coll_gate._ternary_colon("lane < 8 ? a ? ns::b : c : d", 9) == 25
    assert coll_gate._ternary_colon("lane < 8 ? a", 9) == -1
    assert coll_gate._ternary_false_end("a ? b : f(c) ) + 1", 6) == 13
    assert coll_gate._ternary_false_end("a ? b : c ? ns::d : e", 6) == 21
