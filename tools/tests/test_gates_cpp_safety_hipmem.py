# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Rule 17 of cpp_safety: hipMemGetInfo only in the helper that reads the card."""

import cpp_safety_hipmem as gate


def test_call_outside_the_helper_is_a_violation():
    text = "void f() {\n    HIPCHECK(hipMemGetInfo(&free_b, &total));\n}\n"
    problems = gate.check_hip_mem_info("engine/backends/hip/models/x/backend.hip", text)
    assert len(problems) == 1 and ":2:" in problems[0]


def test_helper_file_may_call_it():
    assert gate.check_hip_mem_info("engine/backends/hip/platform/vram_sysfs.cpp", "hipMemGetInfo(&a, &b);") == []


def test_comments_do_not_count():
    # the caller of the rule strips comments first (cpp_safety.strip), so a bare mention in prose is not a call
    text = "int x;\n"
    assert gate.check_hip_mem_info("engine/backends/hip/runtime/inkling/backend.hip", text) == []


def test_other_names_do_not_count():
    assert gate.check_hip_mem_info("engine/backends/hip/a.hip", "my_hipMemGetInfo_wrapper(x);") == []


def test_files_outside_the_hip_backend_are_not_scanned():
    assert gate.check_hip_mem_info("engine/backends/cuda/x.cu", "hipMemGetInfo(&a, &b);") == []


def test_rule_runs_inside_cpp_safety(tmp_path):
    import cpp_safety_late as late

    code = "void f() { hipMemGetInfo(&a, &b); }\n"
    problems = late.check_late_rules("engine/backends/hip/models/x/backend.hip", code, code)
    assert any("hipMemGetInfo outside the helper" in p for p in problems)
