# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for rule 16 of cpp_safety: Windows SDK headers that need <windows.h> come after it."""

from cpp_safety_winhdr import check_win_header_order

REL = "installer/core/win/x.cpp"


def test_sorted_block_puts_tlhelp32_first_and_fails():
    src = "#ifdef _WIN32\n#include <tlhelp32.h>\n#include <windows.h>\n#endif\n"
    problems = check_win_header_order(REL, src)
    assert len(problems) == 1 and ":2:" in problems[0] and "tlhelp32.h" in problems[0]


def test_windows_first_in_its_own_block_passes():
    src = "#include <windows.h>\n\n#include <psapi.h>\n#include <tlhelp32.h>\n"
    assert check_win_header_order(REL, src) == []


def test_other_headers_and_case_are_handled():
    assert check_win_header_order(REL, "#include <vector>\n#include <string>\n") == []
    assert check_win_header_order(REL, "#include <Windows.h>\n#include <ShlObj.h>\n") == []
    assert len(check_win_header_order(REL, "#  include <PSAPI.H>\n#include <windows.h>\n")) == 1
