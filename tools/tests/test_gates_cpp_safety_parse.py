# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for Rules 6 and 9 (Windows CreateProcess guards) in cpp_safety.py and cpp_safety_parse.py."""

import cpp_safety as gate
import cpp_safety_parse as parse_gate
import pytest
from common import repo_root

WIN_PROC_REL = "engine/client/commands/ocr_parse_proc_win.h"
POSIX_PROC_REL = "engine/client/commands/ocr_parse_proc.h"


def test_rule6_passes_live_ocr_parse_proc_headers():
    root = repo_root()
    for rel in (POSIX_PROC_REL, WIN_PROC_REL):
        src = (root / rel).read_text(encoding="utf-8")
        assert gate.check_file(rel, src) == [], f"unexpected violation in live {rel}"


@pytest.mark.parametrize(
    ("needle", "replacement", "expected"),
    [
        ("EXTENDED_STARTUPINFO_PRESENT", "0", "EXTENDED_STARTUPINFO_PRESENT"),
        (
            "PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES",
            "0",
            "PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES",
        ),
        ("PROC_THREAD_ATTRIBUTE_HANDLE_LIST", "0", "PROC_THREAD_ATTRIBUTE_HANDLE_LIST"),
        ("UpdateProcThreadAttribute", "other_proc_attr_fn", "UpdateProcThreadAttribute"),
    ],
)
def test_rule6_flags_mutated_live_ocr_parse_proc_win(needle, replacement, expected):
    src = (repo_root() / WIN_PROC_REL).read_text(encoding="utf-8")
    assert needle in src
    mutated = src.replace(needle, replacement)
    problems = gate.check_file(WIN_PROC_REL, mutated)
    assert len(problems) == 1
    assert "CreateProcessW" in problems[0]
    assert expected in problems[0]


@pytest.mark.parametrize(
    ("rel", "src", "expected_call", "expected_missing"),
    [
        (
            WIN_PROC_REL,
            "bool launch() {\n    return CreateProcessW(a, b, 0, 0, TRUE, CREATE_NO_WINDOW, 0, 0, &si, &pi);\n}\n",
            "CreateProcessW",
            (
                "EXTENDED_STARTUPINFO_PRESENT",
                "UpdateProcThreadAttribute",
                "PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES",
                "PROC_THREAD_ATTRIBUTE_HANDLE_LIST",
            ),
        ),
        (
            "engine/client/commands/ocr_parse_proc.cpp",
            "bool launch() {\n    return CreateProcessA(a, b, 0, 0, TRUE, 0, 0, 0, &si, &pi);\n}\n",
            "CreateProcessA",
            ("EXTENDED_STARTUPINFO_PRESENT",),
        ),
        (
            POSIX_PROC_REL,
            "bool launch() {\n    return CreateProcess(a, b, 0, 0, TRUE, 0, 0, 0, &si, &pi);\n}\n",
            "CreateProcess",
            ("EXTENDED_STARTUPINFO_PRESENT",),
        ),
        (
            WIN_PROC_REL,
            (
                "bool init() {\n"
                "    UpdateProcThreadAttribute(l, 0, PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, &sc, 8, 0, 0);\n"
                "    UpdateProcThreadAttribute(l, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, hs, 8, 0, 0);\n"
                "    return true;\n"
                "}\n"
                "bool safe_launch() {\n"
                "    DWORD f = EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW;\n"
                "    return CreateProcessW(a, b, 0, 0, TRUE, f, 0, 0, &si, &pi);\n"
                "}\n"
                "bool fallback_launch() {\n"
                "    return CreateProcessW(a, b, 0, 0, TRUE, CREATE_NO_WINDOW, 0, 0, &si, &pi);\n"
                "}\n"
            ),
            "CreateProcessW",
            ("EXTENDED_STARTUPINFO_PRESENT",),
        ),
        (
            WIN_PROC_REL,
            (
                "bool launch() {\n"
                "    // UpdateProcThreadAttribute PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES\n"
                '    const char* s = "PROC_THREAD_ATTRIBUTE_HANDLE_LIST EXTENDED_STARTUPINFO_PRESENT";\n'
                "    return CreateProcessW(a, b, 0, 0, TRUE, 0, 0, 0, &si, &pi);\n"
                "}\n"
            ),
            "CreateProcessW",
            (
                "EXTENDED_STARTUPINFO_PRESENT",
                "UpdateProcThreadAttribute",
                "PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES",
                "PROC_THREAD_ATTRIBUTE_HANDLE_LIST",
            ),
        ),
        (
            WIN_PROC_REL,
            "bool truncated() { CreateProcessW(a, b\n",
            "CreateProcessW",
            ("EXTENDED_STARTUPINFO_PRESENT",),
        ),
    ],
)
def test_rule6_flags_unsandboxed_parser_create_process(rel, src, expected_call, expected_missing):
    problems = gate.check_file(rel, src)
    assert len(problems) == 1
    assert expected_call in problems[0]
    for item in expected_missing:
        assert item in problems[0]


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        (
            WIN_PROC_REL,
            (
                "bool launch() {\n"
                "    UpdateProcThreadAttribute(l, 0, PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, &sc, 8, 0, 0);\n"
                "    UpdateProcThreadAttribute(l, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, hs, 8, 0, 0);\n"
                "    return CreateProcessW(a, b, 0, 0, TRUE, EXTENDED_STARTUPINFO_PRESENT, 0, 0, &si, &pi);\n"
                "}\n"
            ),
        ),
        (
            WIN_PROC_REL,
            (
                "bool launch() {\n"
                "    // CreateProcessW(a, b, 0, 0, TRUE, 0, 0, 0, &si, &pi);\n"
                '    const char* msg = "CreateProcessA(a, b)";\n'
                "    return msg != nullptr;\n"
                "}\n"
            ),
        ),
        (
            WIN_PROC_REL,
            (
                "std::string read_it(const char* p) {\n"
                "    std::ifstream f(p);\n"
                "    if (!f) return {};\n"
                "    std::ostringstream oss;\n"
                "    oss << f.rdbuf();\n"
                "    return oss.str();\n"
                "}\n"
            ),
        ),
        (
            "engine/client/commands/app_cmd_proc.h",
            (
                "int launch() {\n"
                "    CreateProcessW(a, b, 0, 0, TRUE, CREATE_NO_WINDOW, 0, 0, &si, &pi);\n"
                "    WaitForSingleObject(pi.hProcess, INFINITE);\n"
                "    return 0;\n"
                "}\n"
            ),
        ),
        (
            "engine/client/tests/test_ocr_parse_proc.cpp",
            "void t() { CreateProcessW(a, b, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n",
        ),
        (
            "engine/client/commands/test_ocr_parse_proc.cpp",
            "void t() { CreateProcessW(a, b, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n",
        ),
    ],
)
def test_rule6_allows_sandboxed_comments_other_launchers_and_tests(rel, src):
    assert gate.check_file(rel, src) == []


def test_rule9_passes_live_engine_and_installer_files():
    root = repo_root()
    for rel in (
        "installer/core/win/win_proc.cpp",
        "engine/client/agents/agent_launch.cpp",
        "engine/client/app.cpp",
        "engine/client/foreground.cpp",
        "engine/client/commands/app_cmd_proc.h",
        "engine/update/proc_win32.cpp",
        WIN_PROC_REL,
    ):
        src = (root / rel).read_text(encoding="utf-8")
        assert gate.check_file(rel, src) == [], f"unexpected violation in live {rel}"


@pytest.mark.parametrize(
    ("rel", "src", "expected_call"),
    [
        (
            "installer/core/win/win_proc.cpp",
            "bool f() { return CreateProcessW(nullptr, cmd, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n",
            "CreateProcessW",
        ),
        (
            "engine/client/agents/agent_launch.cpp",
            "bool f() { return CreateProcessA(NULL, cmd, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n",
            "CreateProcessA",
        ),
        (
            "engine/client/app.cpp",
            "bool f() { return CreateProcess(0, cmd, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n",
            "CreateProcess",
        ),
        (
            "installer/core/win/win_proc.cpp",
            "bool f() { return CreateProcessW(0x0, cmd, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n",
            "CreateProcessW",
        ),
        (
            "installer/core/win/win_proc.cpp",
            "bool f() { return CreateProcessW(((nullptr)), cmd, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n",
            "CreateProcessW",
        ),
        (
            "installer/core/win/win_proc.cpp",
            "bool f() { return CreateProcessW((LPCWSTR)nullptr, cmd, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n",
            "CreateProcessW",
        ),
        (
            "engine/client/foreground.cpp",
            "bool f() { return CreateProcessA(static_cast<LPCSTR>(0), cmd, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n",
            "CreateProcessA",
        ),
        (
            "engine/client/foreground.cpp",
            "bool f() { return CreateProcessA(reinterpret_cast<LPCSTR>(NULL), cmd, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n",
            "CreateProcessA",
        ),
        (
            "engine/client/agents/agent_launch.cpp",
            "bool f(bool b) { return CreateProcessA(b ? nullptr : exe.c_str(), cmd, 0, 0, 1, 0, 0, 0, &si, &pi); }\n",
            "CreateProcessA",
        ),
        (
            "engine/client/agents/agent_launch.cpp",
            "bool f(bool b) { return CreateProcessA((b) ? exe.c_str() : NULL, cmd, 0, 0, 1, 0, 0, 0, &si, &pi); }\n",
            "CreateProcessA",
        ),
        (
            "engine/update/proc_win32.cpp",
            "bool f() { return CreateProcessA(nullptr, cmd, 0, 0, FALSE, 0, 0, 0, &si, &pi); }\n",
            "CreateProcessA",
        ),
        (
            "engine/core/proc.cpp",
            "bool f() { return CreateProcessW(NULL, cmd, 0, 0, FALSE, 0, 0, 0, &si, &pi); }\n",
            "CreateProcessW",
        ),
    ],
)
def test_rule9_flags_null_application_name(rel, src, expected_call):
    problems = gate.check_file(rel, src)
    assert len(problems) == 1
    assert expected_call in problems[0]
    assert "lpApplicationName" in problems[0]
    assert "CWE-427" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        (
            "installer/core/win/win_proc.cpp",
            "bool f() { return CreateProcessW(app.c_str(), cmd, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n",
        ),
        (
            "engine/client/agents/agent_launch.cpp",
            "bool f() { return CreateProcessA(app_path.c_str(), cmd, 0, 0, TRUE, 0, env.data(), 0, &si, &pi); }\n",
        ),
        (
            "installer/core/win/win_proc.cpp",
            'bool f() { return CreateProcessW(L"C:\\\\Win\\\\cmd.exe", cmd, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n',
        ),
        (
            "installer/core/win/win_proc.cpp",
            "bool f() { return CreateProcessW((a).c_str(), cmd, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n",
        ),
        (
            "installer/core/win/win_proc.cpp",
            "bool f() { return CreateProcessHelper(nullptr, cmd); }\n",
        ),
        (
            "installer/core/win/win_proc.cpp",
            "bool truncated() { CreateProcessW(nullptr, cmd\n",
        ),
        (
            "installer/core/win/win_proc.cpp",
            (
                "bool f() {\n"
                "    // CreateProcessW(nullptr, cmd, 0, 0, TRUE, 0, 0, 0, &si, &pi);\n"
                '    const char* s = "CreateProcessA(nullptr, cmd)";\n'
                "    return s != nullptr;\n"
                "}\n"
            ),
        ),
        (
            "installer/tests/test_sys.cpp",
            "bool f() { return CreateProcessW(nullptr, cmd, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n",
        ),
        (
            "engine/client/tests/test_agent_launch.cpp",
            "bool f() { return CreateProcessA(nullptr, cmd, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n",
        ),
        (
            "engine/update/tests/test_update_switch.cpp",
            "bool f() { return CreateProcessA(nullptr, cmd, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n",
        ),
    ],
)
def test_rule9_allows_explicit_app_comments_and_tests(rel, src):
    assert gate.check_file(rel, src) == []


def test_rule9_ignores_non_engine_installer_prefixes():
    src = "bool f() { return CreateProcessA(nullptr, cmd, 0, 0, TRUE, 0, 0, 0, &si, &pi); }\n"
    assert (
        parse_gate.check_win_create_process_app("app/win/proc.cpp", src, gate._match_delim, gate._split_top_args) == []
    )
    assert gate.check_file("app/win/proc.cpp", src) == []
