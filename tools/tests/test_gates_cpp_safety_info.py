# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Rule 19 of cpp_safety: backend::Info is filled by named members, never by a positional list."""

from cpp_safety_info import check_positional_info

REL = "engine/server/tests/test_x.cpp"


def test_the_fault_of_dea38d57_is_red():
    src = 'struct B {\n    backend::Info info() const override { return {"fake", 0, 0, 0, false, 0}; }\n};\n'
    problems = check_positional_info(REL, src)
    assert len(problems) == 1 and ":2:" in problems[0]


def test_variable_and_default_argument_forms_are_red():
    assert len(check_positional_info(REL, 'tona::backend::Info i{"a", 1};\n')) == 1
    assert len(check_positional_info(REL, 'backend::Info i = {"a", 1, 2};\n')) == 1
    assert len(check_positional_info(REL, 'void f(backend::Info info = {"a", 1});\n')) == 1
    assert len(check_positional_info(REL, 'auto x = Info{"a", 1};\n')) == 1


def test_named_members_are_green():
    src = 'backend::Info info() const override { return {.name = "x", .kv_host = true}; }\n'
    assert check_positional_info(REL, src) == []
    assert check_positional_info(REL, 'backend::Info i{.name = "a", .vram_bytes = 1};\n') == []


def test_empty_and_name_only_lists_are_green():
    assert check_positional_info(REL, "Info info() const override { return {}; }\n") == []
    assert check_positional_info(REL, 'Info info() const override { return {"bare"}; }\n') == []


def test_commas_inside_the_name_or_a_call_do_not_count():
    src = 'backend::Info i{make("a, b", f(1, 2))};\n'
    assert check_positional_info(REL, src) == []


def test_the_definition_and_other_infos_are_not_checked():
    assert check_positional_info(REL, "struct Info {\n    int a, b;\n};\n") == []
    assert check_positional_info(REL, 'SomeInfo x{"a", 1};\n') == []
    assert check_positional_info("tools/x.cpp", 'Info i{"a", 1};\n') == []
