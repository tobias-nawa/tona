# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Rule 17, second half: `__builtin_*`, zero-size arrays and Linux-only constants. Red first, then green."""

from cpp_safety_msvc_more import check_msvc_extensions

REL = "engine/server/x.cpp"


def test_builtin_outside_a_guard_is_red():
    problems = check_msvc_extensions(REL, "void f() {\n    __builtin_trap();\n}\n")
    assert len(problems) == 1 and ":2:" in problems[0] and "__builtin_trap" in problems[0]


def test_builtin_inside_a_compiler_guard_is_green():
    assert check_msvc_extensions(REL, "#if defined(__GNUC__)\nvoid f() { __builtin_trap(); }\n#endif\n") == []
    assert check_msvc_extensions(REL, "#ifdef __clang__\nint a = __builtin_ctz(1);\n#endif\n") == []
    assert check_msvc_extensions(REL, "#ifdef _MSC_VER\n#else\nint a = __builtin_ctz(1);\n#endif\n") == []
    assert check_msvc_extensions(REL, "#ifndef _MSC_VER\nint a = __builtin_ctz(1);\n#endif\n") == []


def test_builtin_after_the_guard_is_red_again():
    src = "#if defined(__GNUC__)\nint a = __builtin_ctz(1);\n#endif\nint b = __builtin_ctz(2);\n"
    problems = check_msvc_extensions(REL, src)
    assert len(problems) == 1 and ":4:" in problems[0]


def test_builtins_that_msvc_has_are_green():
    assert check_msvc_extensions(REL, "float f(int k) { return __builtin_bit_cast(float, k); }\n") == []


def test_builtin_in_a_comment_or_a_gpu_backend_is_green():
    assert check_msvc_extensions(REL, "// __builtin_trap is GCC only\n") == []
    assert check_msvc_extensions("engine/backends/hip/kernels/x.h", "int a = __builtin_amdgcn_perm(1, 2, 3);\n") == []


def test_zero_size_array_is_red():
    problems = check_msvc_extensions(REL, "struct S {\n    int tail[0];\n};\n")
    assert len(problems) == 1 and ":2:" in problems[0]


def test_subscript_zero_is_green():
    src = 'size_t n = sizeof buf / sizeof buf[0];\nint f() { return a[0]; }\nconst char* s = "dims[0] == k";\n'
    assert check_msvc_extensions(REL, src) == []


def test_linux_constant_outside_linux_branch_is_red():
    src = "void* p = mmap(0, n, PROT_READ, MAP_PRIVATE | MAP_POPULATE, -1, 0);\n"
    problems = check_msvc_extensions(REL, src)
    assert len(problems) == 1 and "MAP_POPULATE" in problems[0]
    assert len(check_msvc_extensions(REL, "int fd = open(p, O_RDONLY | O_DIRECT);\n")) == 1


def test_linux_constant_in_linux_branch_is_green():
    assert check_msvc_extensions(REL, "#ifdef __linux__\nint fd = open(p, O_DIRECT);\n#endif\n") == []
    src = "#if defined(__APPLE__)\nint a;\n#else\nint fd = open(p, O_DIRECT);\n#endif\n"
    assert check_msvc_extensions(REL, src) == []


def test_linux_constant_in_the_non_windows_branch_of_a_card_backend_is_green():
    src = "#ifdef _WIN32\nint a;\n#else\nint t = CLOCK_BOOTTIME;\n#endif\n"
    assert check_msvc_extensions("engine/backends/hip/platform/x.cpp", src) == []
    assert len(check_msvc_extensions(REL, src)) == 1  # a Mac builds this branch too
