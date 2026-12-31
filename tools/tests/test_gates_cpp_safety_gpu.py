# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for GPU shared-memory barrier guards (Rules 7 and 8) in cpp_safety.py and cpp_safety_gpu.py."""

import cpp_safety as gate
import cpp_safety_gpu as gpu_gate
import pytest
from common import repo_root

KOLIBRI_KERNELS_REL = "engine/backends/hip/models/kolibri1/prefill_kernels.hip"
KOLIBRI_WMMA_REL = "engine/backends/hip/models/kolibri1/prefill_attn_wmma.hip"
TOPK_DEV_REL = "engine/backends/hip/kernels/ops/topk_dev.h"
MATVEC_BARRIER_REL = "engine/backends/hip/kernels/matvec/matvec_barrier.h"
FP8_GEMM_REL = "engine/backends/cuda/kernels/fp8_gemm.h"
MTP_OPS_REL = "engine/backends/cuda/kernels/mtp_ops.h"
PREFILL_OPS_REL = "engine/backends/cuda/kernels/tu/prefill_ops.cu"
Q4_QSA_OPS_REL = "engine/backends/cuda/kernels/tu/q4_qsa_ops.cu"
DEQUANT_STAGED_REL = "engine/backends/cuda/kernels/dequant_q8_staged.h"


def test_rule7_passes_live_gpu_files():
    root = repo_root()
    for rel in (
        KOLIBRI_KERNELS_REL,
        KOLIBRI_WMMA_REL,
        TOPK_DEV_REL,
        MATVEC_BARRIER_REL,
        FP8_GEMM_REL,
        MTP_OPS_REL,
        PREFILL_OPS_REL,
        Q4_QSA_OPS_REL,
        DEQUANT_STAGED_REL,
    ):
        src = (root / rel).read_text(encoding="utf-8")
        assert gate.check_file(rel, src) == [], f"unexpected violation in live {rel}"


@pytest.mark.parametrize(
    ("rel", "fixed_snippet", "broken_snippet", "expected_var"),
    [
        (
            KOLIBRI_KERNELS_REL,
            "    const float out = sm[0];\n    __syncthreads();\n    return out;\n",
            "    return sm[0];\n",
            "sm",
        ),
        (
            KOLIBRI_KERNELS_REL,
            "    const float out = sm[0];\n    __syncthreads();\n    return out;\n",
            "    const float out = sm[0];\n    return out;\n",
            "sm",
        ),
        (
            KOLIBRI_WMMA_REL,
            "    const int cnt = us.cnt;\n    __syncthreads();\n    return cnt;\n",
            "    return us.cnt;\n",
            "us",
        ),
        (
            TOPK_DEV_REL,
            "    const RadixSel out{cur.thr | ((uint32_t)L.pick[0] << shift), L.pick[1]};\n"
            "    __syncthreads();\n    return out;\n",
            "    return {cur.thr | ((uint32_t)L.pick[0] << shift), L.pick[1]};\n",
            "L",
        ),
        (
            FP8_GEMM_REL,
            "    const float out = smem[0];\n    __syncthreads();\n    return out;\n",
            "    return smem[0];\n",
            "smem",
        ),
        (
            MTP_OPS_REL,
            "    const float inv = wsum[0];\n    __syncthreads();\n    return inv;\n",
            "    return wsum[0];\n",
            "wsum",
        ),
        (
            PREFILL_OPS_REL,
            "    const float inv = wsum[0];\n    __syncthreads();\n    return inv;\n",
            "    return wsum[0];\n",
            "wsum",
        ),
        (
            Q4_QSA_OPS_REL,
            "    const QsaThresh out{s_prefix, s_need};\n    __syncthreads();\n    return out;\n",
            "    return {s_prefix, s_need};\n",
            "s_prefix",
        ),
    ],
)
def test_rule7_flags_mutated_live_gpu_files(rel, fixed_snippet, broken_snippet, expected_var):
    src = (repo_root() / rel).read_text(encoding="utf-8")
    assert fixed_snippet in src
    mutated = src.replace(fixed_snippet, broken_snippet, 1)
    problems = gate.check_file(rel, mutated)
    assert len(problems) == 1, f"expected 1 violation for {rel}, got: {problems}"
    assert f"'{expected_var}'" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src", "expected_var"),
    [
        (
            "engine/backends/hip/kernels/test_synth.hip",
            "__device__ float f(float* __restrict__ sm) {\n    *sm = 1.0f;\n    __syncthreads();\n    return *sm;\n}\n",
            "sm",
        ),
        (
            "engine/backends/cuda/kernels/test_synth.cu",
            "__device__ int f(int* sm) {\n    atomicAdd(sm, 1);\n    __syncthreads();\n    return sm[0];\n}\n",
            "sm",
        ),
        (
            "engine/backends/hip/kernels/test_synth.h",
            "__device__ float f(float (&red)[8]) {\n    red[0] = 1.0f;\n    lds_sync();\n    return red[0];\n}\n",
            "red",
        ),
        (
            "engine/backends/hip/kernels/test_synth.hpp",
            "__device__ float f(float& out_ref) {\n    out_ref = 2.0f;\n    __syncthreads();\n    return out_ref;\n}\n",
            "out_ref",
        ),
        (
            "engine/backends/cuda/kernels/test_synth.h",
            "__device__ float f(float x) {\n"
            "    __shared__ float a[4], b;\n"
            "    b = x;\n"
            "    __syncthreads();\n"
            "    return b;\n"
            "}\n",
            "b",
        ),
        (
            "engine/backends/hip/kernels/test_synth.hip",
            "__device__ int f(Pair& p) {\n"
            "    p.cnt = 3;\n"
            "    __syncthreads();\n"
            "    const int out{p.cnt};\n"
            "    return out;\n"
            "}\n",
            "p",
        ),
    ],
)
def test_rule7_flags_unbarriered_shared_returns(rel, src, expected_var):
    # Use a non-test filename because test_* files are excluded by cpp_safety.
    clean_rel = rel.replace("test_synth", "synth")
    problems = gate.check_file(clean_rel, src)
    assert len(problems) == 1, f"expected 1 violation for {clean_rel}, got: {problems}"
    assert f"'{expected_var}'" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        (
            "engine/backends/hip/kernels/synth.hip",
            "__device__ float ok_trailing(float* sm, const float (&ia)[4], const int* c, int&& r, float*) {\n"
            "    sm[0] = ia[0] + c[0] + r;\n"
            "    __syncthreads();\n"
            "    const float out = sm[0];\n"
            "    __syncthreads();\n"
            "    return out;\n"
            "}\n",
        ),
        (
            "engine/backends/hip/kernels/synth.hip",
            "__device__ bool ok_leading_barrier(int x) {\n"
            "    __syncthreads();\n"
            "    __shared__ int aborted;\n"
            "    if (threadIdx.x == 0) aborted = x;\n"
            "    __syncthreads();\n"
            "    return !aborted;\n"
            "}\n",
        ),
        (
            "engine/backends/cuda/kernels/synth.h",
            "__device__ const void* ok_array_decay() {\n"
            "    __shared__ uint64_t grid[4];\n"
            "    grid[0] = 1;\n"
            "    __syncthreads();\n"
            "    return grid;\n"
            "}\n",
        ),
        (
            "engine/backends/hip/kernels/synth.h",
            "__device__ int ok_delegate(Box& L) {\n    L.v = 1;\n    __syncthreads();\n    return helper(L);\n}\n",
        ),
        (
            "engine/backends/hip/kernels/synth.hip",
            "__device__ float ok_loop_reduce(float* red) {\n"
            "    red[0] = 1.0f;\n"
            "    __syncthreads();\n"
            "    float t = 0.0f;\n"
            "    for (int i = 0; i < 4; i++) t += red[i];\n"
            "    return t;\n"
            "}\n",
        ),
        (
            "engine/backends/hip/kernels/synth.hip",
            "__device__ float ok_early_void_and_non_shared(float* sm, int n) {\n"
            "    if (n <= 0) return 0.0f;\n"
            "    sm[0] = 1.0f;\n"
            "    __syncthreads();\n"
            "    const float out = 2.0f;\n"
            "    return out;\n"
            "}\n"
            "__device__ void ok_void(float* sm) {\n"
            "    sm[0] = 1.0f;\n"
            "    __syncthreads();\n"
            "    return;\n"
            "}\n"
            "__device__ int ok_no_barrier(float* sm) { sm[0] = 1; return sm[0]; }\n"
            "__device__ int ok_no_shared(int x) { __syncthreads(); return x; }\n"
            "__global__ void ok_global(float* sm) { sm[0] = 1.0f; __syncthreads(); }\n"
            "float ok_host(float* sm) { sm[0] = 1.0f; __syncthreads(); return sm[0]; }\n",
        ),
        (
            "engine/backends/hip/kernels/synth.hip",
            "__device__ float ok_unwritten_param(float* sm) {\n    __syncthreads();\n    return sm[0];\n}\n",
        ),
        (
            "engine/backends/hip/kernels/synth.hip",
            "__device__ float ok_comment_and_string(float* sm) {\n"
            "    // __syncthreads(); return sm[0];\n"
            '    const char* s = "__syncthreads(); return sm[0];";\n'
            "    return s ? 1.0f : 0.0f;\n"
            "}\n",
        ),
        (
            "engine/backends/hip/kernels/synth.cpp",
            "__device__ float ignored_cpp(float* sm) { sm[0] = 1.0f; __syncthreads(); return sm[0]; }\n",
        ),
        (
            "engine/backends/metal/kernels/synth.h",
            "__device__ float ignored_metal(float* sm) { sm[0] = 1.0f; __syncthreads(); return sm[0]; }\n",
        ),
        (
            "engine/backends/hip/tests/test_synth.hip",
            "__device__ float ignored_test(float* sm) { sm[0] = 1.0f; __syncthreads(); return sm[0]; }\n",
        ),
    ],
)
def test_rule7_allows_safe_patterns_and_other_scopes(rel, src):
    assert gate.check_file(rel, src) == []


def test_rule7_helper_edge_cases():
    # Direct unit tests for defensive parser edge branches in cpp_safety_gpu.
    assert (
        gpu_gate.check_gpu_shared_return("engine/core/x.h", "__device__ __syncthreads()", [], gate._split_top_args)
        == []
    )
    assert (
        gpu_gate.check_gpu_shared_return("engine/backends/hip/x.hip", "__device__ void f(){}", [], gate._split_top_args)
        == []
    )
    assert gpu_gate._extract_func_header("int x; __device__ float f(int a)", 32) == "__device__ float f(int a)"
    assert gpu_gate._extract_param_str("__device__ float broken)") == ""
    assert gpu_gate._parse_local_shared("__shared__ float no_semi", gate._split_top_args) == []
    assert gpu_gate._parse_local_shared("__shared__ ;", gate._split_top_args) == []
    assert gpu_gate._find_return_hazard("__syncthreads(); return sm[0]", [15], [], [("sm", "ptr")]) == []
    assert gpu_gate._find_unbarriered_capture("const float x = 1.0f;", "x", [("sm", "ptr")]) is None
    assert gpu_gate._find_unbarriered_capture("const float y = 1.0f;", "x", [("sm", "ptr")]) is None


def test_rule8_passes_live_gpu_files():
    root = repo_root()
    for rel in (
        MTP_OPS_REL,
        "engine/backends/hip/kernels/ops/mega_op_wait.h",
        "engine/backends/hip/models/granite_docling/vision_kernels.h",
        "engine/backends/hip/runtime/inkling/kernels.hip",
        "engine/backends/cuda/models/granite_docling/vision_kernels.h",
        "engine/backends/cuda/models/kolibri1/kernels_sliding.h",
        "engine/backends/cuda/models/kolibri1/kernels_sparse.h",
    ):
        src = (root / rel).read_text(encoding="utf-8")
        assert gate.check_file(rel, src) == [], f"unexpected Rule 8 violation in live {rel}"


def test_rule8_flags_mutated_mtp_ops():
    src = (repo_root() / MTP_OPS_REL).read_text(encoding="utf-8")
    fixed = (
        "    const float bmax = s_v[0];\n"
        "    __syncthreads();  // Finish reading s_v[0] before warps overwrite s_v below.\n"
    )
    broken = "    const float bmax = s_v[0];\n"
    assert fixed in src
    problems = gate.check_file(MTP_OPS_REL, src.replace(fixed, broken, 1))
    assert len(problems) == 1
    assert "'s_v'" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src", "expected_var"),
    [
        (
            "engine/backends/cuda/kernels/synth.h",
            "__global__ void k(float* out) {\n"
            "    __shared__ float sm[8];\n"
            "    sm[threadIdx.x] = 1.0f;\n"
            "    __syncthreads();\n"
            "    const float m = sm[0];\n"
            "    if ((threadIdx.x & 31) == 0) sm[threadIdx.x / 32] = m;\n"
            "    __syncthreads();\n"
            "    out[0] = sm[0];\n"
            "}\n",
            "sm",
        ),
        (
            "engine/backends/hip/kernels/synth.hip",
            "__device__ void f(float* out) {\n"
            "    __shared__ float s_val;\n"
            "    if (threadIdx.x == 0) s_val = 1.0f;\n"
            "    __syncthreads();\n"
            "    const float v = s_val;\n"
            "    if (threadIdx.x == 0) s_val = 2.0f;\n"
            "    __syncthreads();\n"
            "    out[threadIdx.x] = v + s_val;\n"
            "}\n",
            "s_val",
        ),
    ],
)
def test_rule8_flags_shared_war_hazards(rel, src, expected_var):
    problems = gate.check_file(rel, src)
    assert len(problems) == 1
    assert f"'{expected_var}'" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        (
            "engine/backends/cuda/kernels/synth.h",
            "__global__ void ok_tid0_block(float* out) {\n"
            "    __shared__ float sm[8];\n"
            "    if (tid == 0) {\n"
            "        float g = sm[0];\n"
            "        for (int w = 1; w < 8; ++w) { g += sm[w]; }\n"
            "        sm[0] = g;\n"
            "    }\n"
            "    __syncthreads();\n"
            "    out[0] = sm[0];\n"
            "}\n",
        ),
        (
            "engine/backends/hip/kernels/synth.hip",
            "__device__ void sync_helper() { __syncthreads(); }\n"
            "__device__ void sync_helper_dup() { __syncthreads(); }\n"
            "__device__ void no_sync_helper() {}\n"
            "__global__ void ok_via_helper(float* out) {\n"
            "    __shared__ int flag;\n"
            "    if (tid == 0) flag = 0;\n"
            "    __syncthreads();\n"
            "    if (flag) return;\n"
            "    sync_helper();\n"
            "    if (tid == 0) flag = 1;\n"
            "    __syncthreads();\n"
            "    out[0] = flag;\n"
            "}\n",
        ),
        (
            "engine/backends/hip/kernels/synth.hip",
            "__global__ void ok_no_shared_decl(float* out) { out[0] = 1.0f; }\n"
            "void ok_host_with_shared() {\n"
            "    __shared__ float sm[4];\n"
            "    float x = sm[0];\n"
            "    sm[0] = x;\n"
            "}\n"
            "__global__ void ok_declared_later() {\n"
            "    __syncthreads();\n"
            "    __shared__ float sm[4];\n"
            "    sm[0] = 1.0f;\n"
            "}\n"
            "__global__ void ok_unclosed_tid0() {\n"
            "    __shared__ float sm[4];\n"
            "    if (tid == 0) sm[0] = sm[0] + 1.0f;\n"
            "}\n",
        ),
    ],
)
def test_rule8_allows_safe_patterns(rel, src):
    assert gate.check_file(rel, src) == []


def test_rule8_helper_edge_cases():
    assert gpu_gate.check_gpu_shared_war("engine/core/x.h", "__shared__ float sm[4];", [], gate._split_top_args) == []
    assert gpu_gate.check_gpu_shared_war("engine/backends/hip/x.hip", "int x;", [], gate._split_top_args) == []
    assert gpu_gate._extract_func_name("__device__ float f(int a)") == "f"
    assert gpu_gate._extract_func_name("__device__ (int a)") == ""
    assert gpu_gate._extract_func_name("__device__ broken)") == ""
    assert gpu_gate._mask_tid0_blocks("if (tid == 0) { x = 1;") == "                      "
    assert gpu_gate._mask_tid0_blocks("if (tid == 0) x = 1;\nnext();") == "                    \nnext();"
    assert (
        gpu_gate.check_gpu_shared_war(
            "engine/backends/hip/x.hip",
            "__global__ void k() { __shared__ ; }",
            [(20, 35)],
            gate._split_top_args,
        )
        == []
    )
    assert gpu_gate._barrier_helper_pattern("__device__ () { __syncthreads(); }", [(14, 33)]) is None
    dup = "__device__ void h() { __syncthreads(); }\n__device__ void h() { __syncthreads(); }"
    pat = gpu_gate._barrier_helper_pattern(dup, [(20, 39), (61, 80)])
    assert pat is not None and pat.search("h()") is not None


KOLIBRI_MEGA_SPARSE_REL = "engine/backends/hip/models/kolibri1/mega_op_sparse.h"
KOLIBRI_NVFP4_REL = "engine/backends/hip/models/kolibri1/nvfp4_dev.h"


def test_rule9_passes_live_kolibri_files():
    root = repo_root()
    for rel in (KOLIBRI_KERNELS_REL, KOLIBRI_WMMA_REL, KOLIBRI_MEGA_SPARSE_REL, KOLIBRI_NVFP4_REL):
        src = (root / rel).read_text(encoding="utf-8")
        assert gate.check_file(rel, src) == [], f"unexpected Rule 9 violation in live {rel}"


@pytest.mark.parametrize(
    ("rel", "fixed_snippet", "broken_snippet", "expected_substr"),
    [
        (
            KOLIBRI_KERNELS_REL,
            "        pf_norm_head128(kh, a.k_norm, {a.eps, 0.0f, 0, false}, lane);\n"
            "        kolibri::wave_mem_fence();\n",
            "        pf_norm_head128(kh, a.k_norm, {a.eps, 0.0f, 0, false}, lane);\n",
            "nvfp4_pack_head_wave('kh')",
        ),
        (
            KOLIBRI_KERNELS_REL,
            "    mean[i] = acc * (1.0f / (float)a.pblk);\n    __syncthreads();\n",
            "    mean[i] = acc * (1.0f / (float)a.pblk);\n",
            "nvfp4_pack_head_wave('mean')",
        ),
        (
            KOLIBRI_WMMA_REL,
            "    }\n    kolibri::wave_mem_fence();\n    const bool valid = (b < a.n) && (r16 < n_route);\n",
            "    }\n    const bool valid = (b < a.n) && (r16 < n_route);\n",
            "cross-lane NVFP4 read follows nvfp4_pack_head_wave()",
        ),
        (
            KOLIBRI_MEGA_SPARSE_REL,
            "        kolibri_norm_head128(kh, kn, {eps, 0.0f, 0, false}, c.lane);\n"
            "        kolibri::wave_mem_fence();\n",
            "        kolibri_norm_head128(kh, kn, {eps, 0.0f, 0, false}, c.lane);\n",
            "nvfp4_pack_head_wave('kh')",
        ),
    ],
)
def test_rule9_flags_mutated_live_kolibri_files(rel, fixed_snippet, broken_snippet, expected_substr):
    src = (repo_root() / rel).read_text(encoding="utf-8")
    assert fixed_snippet in src
    problems = gate.check_file(rel, src.replace(fixed_snippet, broken_snippet, 1))
    assert len(problems) == 1, f"expected 1 violation for {rel}, got: {problems}"
    assert expected_substr in problems[0]


def test_rule9_synthetic_and_edge_cases():
    rel = "engine/backends/hip/models/kolibri1/synth.hip"
    bad_dot = (
        "__device__ float f(const float* q, uint8_t* dst, const uint8_t* k, int lane) {\n"
        "    kolibri::nvfp4_pack_head_wave(q, dst, lane);\n"
        "    return kolibri::nvfp4_dot128(dst, k);\n"
        "}\n"
    )
    assert len(gate.check_file(rel, bad_dot)) == 1
    ok_host = (
        "void host_fn(float* x, uint8_t* dst, int lane) {\n"
        "    x[lane] = 1.0f;\n"
        "    kolibri::nvfp4_pack_head_wave(x, dst, lane);\n"
        "}\n"
        "__device__ void ok_fenced(float* x, uint8_t* dst, int lane) {\n"
        "    x[lane] = 1.0f;\n"
        "    kolibri::wave_mem_fence();\n"
        "    kolibri::nvfp4_pack_head_wave(x, dst, lane);\n"
        "    __builtin_amdgcn_wave_barrier();\n"
        "    (void)kolibri::nvfp4_read_val(dst, lane);\n"
        "}\n"
    )
    assert gate.check_file(rel, ok_host) == []
    assert gpu_gate.check_gpu_wave_pack_fence("engine/core/x.h", "nvfp4_pack_head_wave(a, b, 0);", []) == []
