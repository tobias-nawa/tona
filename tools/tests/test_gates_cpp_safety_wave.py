# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for HIP wavefront LDS barrier fence guard (Rule 11) in cpp_safety.py and cpp_safety_gpu.py."""

import cpp_safety as gate
import pytest
from common import repo_root

LILICORR_REL = "engine/backends/hip/models/nemotron_h/lilicorr_gpu_kernels.hip"
MATVEC_BARRIER_REL = "engine/backends/hip/kernels/matvec/matvec_barrier.h"
MATVEC_ROWS_REL = "engine/backends/hip/kernels/matvec/matvec_rows_float.h"
MEGA_ATTN_REL = "engine/backends/hip/kernels/ops/mega_op_attn.h"
MEGA_DATTN_REL = "engine/backends/hip/kernels/ops/mega_op_dattn.h"
NVFP4_DEV_REL = "engine/backends/hip/models/kolibri1/nvfp4_dev.h"


def test_rule11_passes_live_hip_files():
    root = repo_root()
    for rel in (LILICORR_REL, MATVEC_BARRIER_REL, MATVEC_ROWS_REL, MEGA_ATTN_REL, MEGA_DATTN_REL, NVFP4_DEV_REL):
        src = (root / rel).read_text(encoding="utf-8")
        assert gate.check_file(rel, src) == [], f"unexpected violation in live {rel}"


@pytest.mark.parametrize(
    ("rel", "fixed_snippet", "broken_snippet"),
    [
        (
            LILICORR_REL,
            "    wave_lds_barrier();\n    for (int step =",
            "    __builtin_amdgcn_wave_barrier();\n    for (int step =",
        ),
        (
            LILICORR_REL,
            "    wave_lds_barrier();\n    float sum = 0.0f;",
            "    __builtin_amdgcn_wave_barrier();\n    float sum = 0.0f;",
        ),
        (
            MATVEC_ROWS_REL,
            "        wave_lds_barrier();\n        const float* xb =",
            "        __builtin_amdgcn_wave_barrier();\n        const float* xb =",
        ),
        (
            MEGA_ATTN_REL,
            "        wave_lds_barrier();  // reuse sw",
            "        __builtin_amdgcn_wave_barrier();  // reuse sw",
        ),
        (
            MEGA_DATTN_REL,
            "        wave_lds_barrier();  // reuse sw",
            "        __builtin_amdgcn_wave_barrier();  // reuse sw",
        ),
    ],
)
def test_rule11_flags_mutated_live_hip_files(rel, fixed_snippet, broken_snippet):
    src = (repo_root() / rel).read_text(encoding="utf-8")
    assert fixed_snippet in src
    problems = gate.check_file(rel, src.replace(fixed_snippet, broken_snippet, 1))
    assert len(problems) == 1, f"expected 1 violation for {rel}, got: {problems}"
    assert "__builtin_amdgcn_wave_barrier()" in problems[0]


def test_rule11_rejects_bare_and_half_fenced_wave_barrier_in_lds_kernels():
    rel = "engine/backends/hip/models/nemotron_h/synth_wave.hip"
    bare = (
        "__global__ void k_bare(float* out) {\n"
        "    __shared__ float sh[32];\n"
        "    sh[threadIdx.x] = 1.0f;\n"
        "    __builtin_amdgcn_wave_barrier();\n"
        "    out[threadIdx.x] = sh[threadIdx.x ^ 1];\n"
        "}\n"
    )
    only_rel = (
        "__global__ void k_rel(float* out) {\n"
        "    extern __shared__ float sh[];\n"
        "    sh[threadIdx.x] = 1.0f;\n"
        '    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");\n'
        "    __builtin_amdgcn_wave_barrier();\n"
        "    out[threadIdx.x] = sh[threadIdx.x ^ 1];\n"
        "}\n"
    )
    only_acq = (
        "__device__ void f_acq(float* out, float* lds) {\n"
        "    lds[threadIdx.x] = 1.0f;\n"
        "    __builtin_amdgcn_wave_barrier();\n"
        '    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");\n'
        "    out[threadIdx.x] = lds[threadIdx.x ^ 1];\n"
        "}\n"
    )
    for src in (bare, only_rel, only_acq):
        problems = gate.check_file(rel, src)
        assert len(problems) == 1, f"expected 1 violation, got: {problems}"
        assert "__builtin_amdgcn_wave_barrier()" in problems[0]


def test_rule11_accepts_fenced_helper_and_non_lds_functions():
    rel = "engine/backends/hip/models/nemotron_h/synth_wave_ok.hip"
    ok_src = (
        "__global__ void k_fenced(float* out) {\n"
        "    __shared__ float sh[32];\n"
        "    sh[threadIdx.x] = 1.0f;\n"
        '    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");\n'
        "    __builtin_amdgcn_wave_barrier();\n"
        '    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");\n'
        "    out[threadIdx.x] = sh[threadIdx.x ^ 1];\n"
        "}\n"
        "__global__ void k_helper(float* out) {\n"
        "    __shared__ float sh[32];\n"
        "    sh[threadIdx.x] = 1.0f;\n"
        "    wave_lds_barrier();\n"
        "    out[threadIdx.x] = sh[threadIdx.x ^ 1];\n"
        "}\n"
        "__device__ void f_no_lds(float* out) {\n"
        "    out[threadIdx.x] = 1.0f;\n"
        "    __builtin_amdgcn_wave_barrier();\n"
        "}\n"
    )
    assert gate.check_file(rel, ok_src) == []
