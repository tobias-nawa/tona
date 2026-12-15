# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for HIP wavefront LDS barrier guard (Rule 11) and default-template-arg function coverage in cpp_safety."""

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


def test_default_template_arg_funcs_caught_by_rules_7_8_9_and_11():
    hip_rel = "engine/backends/hip/kernels/synth_tpl.hip"
    cuda_rel = "engine/backends/cuda/kernels/synth_tpl.cu"

    # Rule 7: __device__ helper with default template argument returning unbarriered shared read.
    rule7_bad = (
        "template <int NB, bool Flag = false>\n"
        "__device__ float load_sm(float* sm) {\n"
        "    sm[0] = 1.0f;\n"
        "    __syncthreads();\n"
        "    return sm[0];\n"
        "}\n"
    )
    probs = gate.check_file(hip_rel, rule7_bad)
    assert len(probs) == 1 and "'sm'" in probs[0]

    # Rule 7 inside a templated struct with default template arguments on both class and method.
    rule7_member_bad = (
        "template <typename T = float>\n"
        "struct Reader {\n"
        "    template <int NB, bool Flag = false>\n"
        "    __device__ T load(T* sm) {\n"
        "        sm[0] = T(1);\n"
        "        __syncthreads();\n"
        "        return sm[0];\n"
        "    }\n"
        "};\n"
    )
    probs = gate.check_file(cuda_rel, rule7_member_bad)
    assert len(probs) == 1 and "'sm'" in probs[0]

    # Rule 8: __global__ kernel with default template argument and local __shared__ WAR hazard.
    rule8_bad = (
        "template <int NB, bool Flag = false>\n"
        "__global__ void k_war(float* out) {\n"
        "    __shared__ float sm[NB];\n"
        "    sm[threadIdx.x] = 1.0f;\n"
        "    __syncthreads();\n"
        "    const float v = sm[0];\n"
        "    if ((threadIdx.x & 31) == 0) sm[threadIdx.x / 32] = v;\n"
        "    __syncthreads();\n"
        "    out[0] = sm[0];\n"
        "}\n"
    )
    probs = gate.check_file(cuda_rel, rule8_bad)
    assert len(probs) == 1 and "'sm'" in probs[0]

    # Rule 9: __device__ helper with default template argument and unfenced nvfp4_pack_head_wave.
    rule9_bad = (
        "template <int NB, bool Flag = false>\n"
        "__device__ float pack_read(const float* q, uint8_t* dst, const uint8_t* k, int lane) {\n"
        "    kolibri::nvfp4_pack_head_wave(q, dst, lane);\n"
        "    return kolibri::nvfp4_dot128(dst, k);\n"
        "}\n"
    )
    probs = gate.check_file(hip_rel, rule9_bad)
    assert len(probs) == 1 and "nvfp4_pack_head_wave" in probs[0]

    # Rule 11: __global__ and __device__ HIP LDS functions with default template arguments.
    rule11_global_bad = (
        "template <int NB, bool Flag = false>\n"
        "__global__ void k_wave(float* out) {\n"
        "    __shared__ float sh[NB];\n"
        "    sh[threadIdx.x] = 1.0f;\n"
        "    __builtin_amdgcn_wave_barrier();\n"
        "    out[threadIdx.x] = sh[threadIdx.x ^ 1];\n"
        "}\n"
    )
    rule11_device_bad = (
        "template <int NB, bool Flag = false>\n"
        "__device__ void f_wave(float* out, float* lds) {\n"
        "    lds[threadIdx.x] = 1.0f;\n"
        "    __builtin_amdgcn_wave_barrier();\n"
        "    out[threadIdx.x] = lds[threadIdx.x ^ 1];\n"
        "}\n"
    )
    for src in (rule11_global_bad, rule11_device_bad):
        probs = gate.check_file(hip_rel, src)
        assert len(probs) == 1 and "__builtin_amdgcn_wave_barrier()" in probs[0]


def test_default_template_arg_safe_patterns_and_non_functions():
    hip_rel = "engine/backends/hip/kernels/synth_tpl_ok.hip"
    safe_src = (
        "template <int NB, bool Flag = false>\n"
        "__device__ float load_sm_ok(float* sm) {\n"
        "    sm[0] = 1.0f;\n"
        "    __syncthreads();\n"
        "    const float out = sm[0];\n"
        "    __syncthreads();\n"
        "    return out;\n"
        "}\n"
        "template <int NB, bool Flag = false>\n"
        "__device__ void sync_helper() { __syncthreads(); }\n"
        "template <int NB, bool Flag = false>\n"
        "__global__ void k_helper_ok(float* out) {\n"
        "    __shared__ int flag;\n"
        "    if (tid == 0) flag = 0;\n"
        "    __syncthreads();\n"
        "    if (flag) return;\n"
        "    sync_helper<NB>();\n"
        "    if (tid == 0) flag = 1;\n"
        "    __syncthreads();\n"
        "    out[0] = flag;\n"
        "}\n"
        "template <int NB, bool Flag = false>\n"
        "__global__ void k_wave_ok(float* out) {\n"
        "    __shared__ float sh[NB];\n"
        "    sh[threadIdx.x] = 1.0f;\n"
        '    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");\n'
        "    __builtin_amdgcn_wave_barrier();\n"
        '    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");\n'
        "    out[threadIdx.x] = sh[threadIdx.x ^ 1];\n"
        "}\n"
    )
    assert gate.check_file(hip_rel, safe_src) == []

    # Non-function templated declarations with default args must still be rejected by _is_func_def_header.
    non_funcs = (
        "template <int N = 4> constexpr int kArr[2] = {1, 2};\n"
        "template <int N = 4> constexpr auto kFn = [](int x) { return x; };\n"
        "template <class T = int> union Box { T x; };\n"
        "template <class P = int> concept Kern = requires(int a) { a; };\n"
    )
    assert gate._find_func_spans(gate.strip_comments_and_strings(non_funcs)) == []


def test_rule11_flags_mutated_live_default_template_arg_hip_kernel():
    rel = "engine/backends/hip/kernels/ops/mega_op_wait.h"
    src = (repo_root() / rel).read_text(encoding="utf-8")
    assert gate.check_file(rel, src) == []
    anchor = "    if (!ok) return;\n"
    assert anchor in src
    mutated = src.replace(anchor, anchor + "    __builtin_amdgcn_wave_barrier();\n", 1)
    probs = gate.check_file(rel, mutated)
    assert len(probs) == 1 and "__builtin_amdgcn_wave_barrier()" in probs[0]
