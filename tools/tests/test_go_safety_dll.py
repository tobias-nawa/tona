# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for Rule 12 (System32-pinned Windows DLL loading) in go_safety.py and go_safety_dll.py."""

import go_safety
import pytest
from common import repo_root

LIVE_WINDOWS_DLL_FILES = (
    "app/internal/extract/wic_windows.go",
    "app/internal/notify/tray_windows.go",
    "app/internal/parseclient/appcontainer_windows.go",
    "app/parse/internal/sandbox/appcontainer_windows.go",
    "app/parse/internal/sandbox/sandbox_windows.go",
    "app/parse/internal/sandbox/sysdll_windows.go",
)


@pytest.mark.parametrize("rel", LIVE_WINDOWS_DLL_FILES)
def test_rule12_passes_live_windows_files(rel):
    src = (repo_root() / rel).read_text(encoding="utf-8")
    assert go_safety.check_file(rel, src) == []


def test_rule12_flags_mutated_live_appcontainer_windows():
    rel = "app/internal/parseclient/appcontainer_windows.go"
    src = (repo_root() / rel).read_text(encoding="utf-8")
    fixed = 'windows.NewLazySystemDLL("userenv.dll")'
    broken = 'syscall.NewLazyDLL("userenv.dll")'
    assert fixed in src
    problems = go_safety.check_file(rel, src.replace(fixed, broken, 1))
    assert len(problems) == 1, f"expected 1 violation, got: {problems}"
    assert "syscall.NewLazyDLL" in problems[0]
    assert "windows.NewLazySystemDLL" in problems[0]


def test_rule12_flags_mutated_live_parse_sandbox():
    rel = "app/parse/internal/sandbox/appcontainer_windows.go"
    src = (repo_root() / rel).read_text(encoding="utf-8")
    fixed = 'newLazySystemDLL("userenv.dll")'
    broken = 'syscall.NewLazyDLL("userenv.dll")'
    assert fixed in src
    problems = go_safety.check_file(rel, src.replace(fixed, broken, 1))
    assert len(problems) == 1, f"expected 1 violation, got: {problems}"
    assert "syscall.NewLazyDLL" in problems[0]
    assert "LOAD_LIBRARY_SEARCH_SYSTEM32" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src", "expected_call"),
    [
        (
            "app/internal/parseclient/appcontainer_windows.go",
            'package parseclient\nvar d = syscall.NewLazyDLL("userenv.dll")\n',
            "syscall.NewLazyDLL",
        ),
        (
            "app/internal/notify/tray_windows.go",
            'package notify\nvar d = syscall.NewLazyDLL("kernel32.dll")\n',
            "syscall.NewLazyDLL",
        ),
        (
            "app/internal/notify/tray_windows.go",
            'package notify\nfunc f() { _, _ = syscall.LoadDLL("userenv.dll") }\n',
            "syscall.LoadDLL",
        ),
        (
            "app/internal/notify/tray_windows.go",
            'package notify\nvar d = syscall.MustLoadDLL("advapi32.dll")\n',
            "syscall.MustLoadDLL",
        ),
        (
            "app/internal/notify/tray_windows.go",
            'package notify\nfunc f() { _, _ = syscall.LoadLibrary("kernel32.dll") }\n',
            "syscall.LoadLibrary",
        ),
        (
            "app/internal/extract/wic_windows.go",
            'package extract\nvar d = windows.NewLazyDLL("ole32.dll")\n',
            "windows.NewLazyDLL",
        ),
        (
            "app/internal/extract/wic_windows.go",
            'package extract\nfunc f() { _, _ = windows.LoadDLL("ole32.dll") }\n',
            "windows.LoadDLL",
        ),
        (
            "app/internal/extract/wic_windows.go",
            'package extract\nvar d = windows.MustLoadDLL("ole32.dll")\n',
            "windows.MustLoadDLL",
        ),
        (
            "app/internal/extract/wic_windows.go",
            'package extract\nfunc f() { _, _ = windows.LoadLibrary("ole32.dll") }\n',
            "windows.LoadLibrary",
        ),
        (
            "app/parse/internal/sandbox/appcontainer_windows.go",
            'package sandbox\nvar d = syscall.NewLazyDLL("userenv.dll")\n',
            "syscall.NewLazyDLL",
        ),
        (
            "app/parse/internal/sandbox/sandbox_windows.go",
            'package sandbox\nfunc f() { _, _ = syscall.LoadDLL("kernel32.dll") }\n',
            "syscall.LoadDLL",
        ),
        (
            "app/parse/internal/sandbox/sysdll_windows.go",
            'package sandbox\nfunc f() { _, _ = syscall.LoadLibrary("userenv.dll") }\n',
            "syscall.LoadLibrary",
        ),
        (
            "app/parse/internal/sandbox/sysdll_windows.go",
            "package sandbox\nfunc f(name string) { _, _ = syscall.LoadLibrary(name) }\n",
            "syscall.LoadLibrary",
        ),
        (
            "app/parse/internal/sandbox/sysdll_windows.go",
            'package sandbox\nfunc f(suf string) { _, _ = syscall.LoadLibrary("kernel32.dll" + suf) }\n',
            "syscall.LoadLibrary",
        ),
    ],
)
def test_rule12_flags_unsafe_windows_dll_loads(rel, src, expected_call):
    problems = go_safety.check_file(rel, src)
    assert len(problems) == 1, f"expected 1 violation for {rel}, got: {problems}"
    assert expected_call in problems[0]
    assert "CWE-427" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        (
            "app/internal/parseclient/appcontainer_windows.go",
            'package parseclient\nvar d = windows.NewLazySystemDLL("userenv.dll")\n',
        ),
        (
            "app/internal/parseclient/appcontainer_windows.go",
            (
                "package parseclient\n"
                'func f() { _, _ = windows.LoadLibraryEx("userenv.dll", 0, '
                "windows.LOAD_LIBRARY_SEARCH_SYSTEM32) }\n"
            ),
        ),
        (
            "app/parse/internal/sandbox/sysdll_windows.go",
            'package sandbox\nfunc f() { _, _ = syscall.LoadLibrary("kernel32.dll") }\n',
        ),
        (
            "app/parse/internal/sandbox/sysdll_windows.go",
            'package sandbox\nfunc f() { _, _ = syscall.LoadLibrary("KERNEL32.DLL") }\n',
        ),
        (
            "app/parse/internal/sandbox/appcontainer_windows.go",
            'package sandbox\nvar d = newLazySystemDLL("userenv.dll")\n',
        ),
        (
            "app/internal/notify/tray_windows.go",
            'package notify\n// syscall.NewLazyDLL("userenv.dll")\nconst note = "syscall.LoadDLL"\n',
        ),
        (
            "app/internal/notify/tray_windows_test.go",
            'package notify\nvar d = syscall.NewLazyDLL("userenv.dll")\n',
        ),
        (
            "tools/other/main.go",
            'package main\nvar d = syscall.NewLazyDLL("userenv.dll")\n',
        ),
    ],
)
def test_rule12_allows_system32_loads_bootstrap_comments_and_tests(rel, src):
    assert go_safety.check_file(rel, src) == []
