# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""hip_mem_info gate: hipMemGetInfo only in the helper that reads the card."""

import hip_mem_info as gate


def test_call_outside_the_helper_is_a_violation():
    text = "void f() {\n    HIPCHECK(hipMemGetInfo(&free_b, &total));\n}\n"
    problems = gate.check_file("engine/backends/hip/models/x/backend.hip", text)
    assert len(problems) == 1 and ":2:" in problems[0]


def test_helper_file_may_call_it():
    assert gate.check_file("engine/backends/hip/platform/vram_sysfs.cpp", "hipMemGetInfo(&a, &b);") == []


def test_comments_do_not_count():
    text = "// hipMemGetInfo does not see the desktop\n/* hipMemGetInfo( */\nint x;\n"
    assert gate.check_file("engine/backends/hip/runtime/inkling/backend.hip", text) == []


def test_other_names_do_not_count():
    assert gate.check_file("engine/backends/hip/a.hip", "my_hipMemGetInfo_wrapper(x);") == []
