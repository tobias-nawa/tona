# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for rule 17 of cpp_safety: POSIX-only headers and calls in code that MSVC compiles."""

from cpp_safety_msvc import ISA_HEADER, check_msvc_portability

REL = "engine/server/tests/prompt_cache/test_x.cpp"


def test_unistd_header_fails():
    src = '#include <unistd.h>\n\n#include <cstdio>\n#include "testing/test_support.h"\n'
    problems = check_msvc_portability(REL, src)
    assert len(problems) == 1 and ":1:" in problems[0] and "unistd.h" in problems[0]


def test_guarded_headers_pass():
    src = "#ifndef _WIN32\n#include <unistd.h>\n#endif\n"
    assert check_msvc_portability(REL, src) == []
    src = "#if !defined(_WIN32)\n#include <sys/mman.h>\n#endif\n"
    assert check_msvc_portability(REL, src) == []
    src = "#ifdef _WIN32\n#include <windows.h>\n#else\n#include <unistd.h>\n#endif\n"
    assert check_msvc_portability(REL, src) == []
    src = "#if defined(__APPLE__)\n#include <sys/sysctl.h>\n#elif defined(_WIN32)\n#include <windows.h>\n"
    src += "#elif defined(__linux__)\n#include <sys/resource.h>\n#include <unistd.h>\n#endif\n"
    assert check_msvc_portability(REL, src) == []


def test_headers_that_msvc_has_pass():
    assert check_msvc_portability(REL, "#include <fcntl.h>\n#include <sys/stat.h>\n#include <signal.h>\n") == []


def test_the_branch_after_a_windows_branch_does_not_count_as_windows():
    src = "#ifdef _WIN32\n#include <windows.h>\n#else\n#include <unistd.h>\n#endif\n#include <unistd.h>\n"
    problems = check_msvc_portability(REL, src)
    assert len(problems) == 1 and ":6:" in problems[0]


def test_setenv_and_unsetenv_fail():
    src = 'void f() {\n    unsetenv("A");\n    setenv("A", "1", 1);\n    ::setenv("B", "2", 1);\n}\n'
    problems = check_msvc_portability(REL, src)
    assert [p.split(":")[1] for p in problems] == ["2", "3", "4"]


def test_wrappers_and_comments_pass():
    src = 'void f() {\n    tona::test::set_env("A", "1");\n    tona::test::unset_env("A");\n'
    src += '    // setenv("A", "1", 1);\n}\n'
    assert check_msvc_portability(REL, src) == []
    guarded = '#ifndef _WIN32\nvoid f() { setenv("A", "1", 1); }\n#endif\n'
    assert check_msvc_portability(REL, guarded) == []


def test_path_c_str_into_a_narrow_parameter_fails():
    src = (
        "void f(const fs::path& base) {\n"
        '    const fs::path dir = base / "gen";\n'
        '    const EnvVar prompt_cache("TONA_PROMPT_CACHE", dir.c_str());\n'
        '    EnvGuard g_disk("TONA_PROMPT_CACHE", dir.c_str());\n'
        '    FILE* f = fopen(dir.c_str(), "w");\n'
        "}\n"
    )
    problems = check_msvc_portability(REL, src)
    assert [p.split(":")[1] for p in problems] == ["3", "4", "5"]
    assert all("string().c_str()" in p for p in problems)


def test_path_string_and_plain_strings_pass():
    src = (
        "void f(const fs::path& dir, const std::string& name) {\n"
        '    const EnvVar a("K", dir.string().c_str());\n'
        '    const EnvVar b("K", name.c_str());\n'
        "}\n"
    )
    assert check_msvc_portability(REL, src) == []


def test_apple_only_files_are_skipped():
    assert check_msvc_portability("engine/backends/metal/tests/test_x.cpp", 'void f() { setenv("A", "1", 1); }\n') == []
    assert check_msvc_portability("engine/client/window/window_macos.mm", "#include <unistd.h>\n") == []


def test_bare_isa_macros_fail_outside_the_shared_header():
    src = "#if defined(__AVX2__) && defined(__FMA__)\n#endif\n#if defined(__F16C__) || defined(__BMI2__)\n#endif\n"
    problems = check_msvc_portability("engine/cpu/ops/attn.cpp", src)
    assert [p.split(":")[1] for p in problems] == ["1", "3"]
    assert check_msvc_portability(ISA_HEADER, src) == []
    assert check_msvc_portability(REL, "// the __FMA__ macro is explained in x86_isa.h\n") == []


def test_negated_posix_and_has_include_and_cmake_or_win32():
    from cpp_safety_msvc import _cmake_branch_posix_only

    assert len(check_msvc_portability(REL, "#if !defined(__linux__)\n#include <unistd.h>\n#endif\n")) == 1
    assert len(check_msvc_portability(REL, "#ifndef __linux__\n#include <unistd.h>\n#endif\n")) == 1
    assert len(check_msvc_portability(REL, '#if __has_include("a.h")\nsetenv("A", "B", 1);\n#endif\n')) == 1
    assert check_msvc_portability(REL, "#if __has_include(<unistd.h>)\n#include <unistd.h>\n#endif\n") == []
    assert (
        len(check_msvc_portability(REL, "#if defined(__linux__) || defined(_WIN32)\n#include <unistd.h>\n#endif\n"))
        == 1
    )
    assert _cmake_branch_posix_only("if", "UNIX OR WIN32", False) is False
    assert _cmake_branch_posix_only("if", "NOT UNIX", False) is False
    assert _cmake_branch_posix_only("if", "UNIX OR APPLE", False) is True
    assert _cmake_branch_posix_only("if", "UNIX AND NOT WIN32", False) is True
