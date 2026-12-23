# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for rule 18 of cpp_safety: no declaration named like a macro of the Windows SDK headers."""

from cpp_safety_winmacro import check_win_macro_names, windows_macro_names

REL = "engine/x/y.cpp"


def test_the_list_has_the_names_that_broke_the_build():
    names = windows_macro_names()
    assert {"near", "far", "small", "interface", "IN", "OUT", "ERROR", "CONST", "VOID"} <= names
    assert not {"errno", "environ", "NULL"} & names


def test_local_variable_named_near_is_reported():
    src = "void f() {\n    const bool near = a < b;\n}\n"
    problems = check_win_macro_names(REL, src)
    assert len(problems) == 1 and ":2:" in problems[0] and "`near`" in problems[0]


def test_parameter_function_and_member_names():
    src = "bool near(double a, double b);\nvoid g(int far);\nstruct S { bool small = false; };\n"
    assert [p.split(":")[1] for p in check_win_macro_names(REL, src)] == ["1", "2", "3"]


def test_enumerators_and_static_constants():
    src = "enum Level { OK, ERROR, FATAL = 3 };\nstatic constexpr unsigned OUT = 1;\n"
    names = [p.split("`")[1] for p in check_win_macro_names(REL, src)]
    assert names == ["ERROR", "OUT"]


def test_api_alias_names_are_declarations_too():
    assert len(check_win_macro_names(REL, "int GetMessage;\n")) == 1


def test_calls_member_access_and_text_are_not_reported():
    src = (
        "// the near end of the small buffer\n"
        'const char* t = "near and far";\n'
        "auto x = ::GetMessage(h, nullptr, 0, 0);\n"
        "return small;\n"
        "double d = a.far + b->near;\n"
        "int errno_saved = errno;\n"
    )
    assert check_win_macro_names(REL, src) == []


def test_lines_only_a_posix_build_compiles_are_skipped():
    src = "#ifndef _WIN32\nconst bool near = true;\n#endif\n"
    assert check_win_macro_names(REL, src) == []


def test_objective_c_is_not_compiled_on_windows():
    assert check_win_macro_names("engine/backends/metal/x.mm", "const bool near = true;\n") == []


def test_pointer_reference_and_declarator_list_forms():
    src = "void f(int *near, const T& far);\nint a, near;\nchar* name = nullptr, **small = nullptr;\n"
    assert [p.split(":")[1] for p in check_win_macro_names(REL, src)] == ["1", "2", "3"]


def test_initializer_lists_and_calls_are_not_declarator_lists():
    src = "SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};\nint x = f(a, near);\nauto t = std::pair{1, ERROR};\n"
    assert check_win_macro_names(REL, src) == []
