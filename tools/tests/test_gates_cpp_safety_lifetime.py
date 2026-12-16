# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for Rules 11 and 12 in tools/gates/cpp_safety_lifetime.py (through cpp_safety.check_file)."""

import cpp_safety as gate
import pytest


def test_rule11_flags_bare_dump_in_server_code():
    src = 'void f() {\n    res.set_content(body.dump(), "x");\n    p->dump ( );\n}\n'
    problems = gate.check_file("engine/server/routes_status.cpp", src)
    assert len(problems) == 2
    assert "routes_status.cpp:2" in problems[0]
    assert "error_handler_t::replace" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        ("engine/server/a.cpp", "x.dump(-1, ' ', false, json::error_handler_t::replace);\n"),
        ("engine/server/a.cpp", "int n = 1;\n"),
        ("engine/server/tests/test_a.cpp", "x.dump();\n"),
        ("engine/apps/tona_chat.cpp", "x.dump();\n"),
        ("engine/server/a.cpp", '// x.dump()\nconst char* s = "x.dump()";\n'),
    ],
)
def test_rule11_allows_lossless_dump_tests_other_dirs_and_comments(rel, src):
    assert gate.check_file(rel, src) == []


@pytest.mark.parametrize(
    ("rel", "member"),
    [
        ("engine/models/chat/chat_qwen3.h", "const json& tools_;"),
        ("engine/models/kolibri1/chat/chat_kolibri.h", "const nlohmann::json &tools_;"),
        ("engine/models/chat/chat_x.cpp", "const std::string& name_;"),
        ("engine/models/chat/chat_x.h", "std::string_view& view_;"),
    ],
)
def test_rule12_flags_reference_members_in_chat_classes(rel, member):
    problems = gate.check_file(rel, f"class P {{\n    {member}\n}};\n")
    assert len(problems) == 1
    assert "reference member" in problems[0]
    assert ":2:" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        ("engine/models/chat/chat_qwen3.h", "json tools_;\n"),
        ("engine/models/chat/chat_qwen3.h", "void f(const json& tools);\n"),
        ("engine/models/chat/chat_qwen3.h", "const std::vector<int>& v_;\n"),
        ("engine/models/granite/other.h", "const json& tools_;\n"),
        ("engine/server/context/x.h", "const json& tools_;\n"),
    ],
)
def test_rule12_allows_values_parameters_and_non_chat_files(rel, src):
    assert gate.check_file(rel, src) == []


def test_rule13_flags_unsanitized_json_text_streamed_in_client():
    src = 'void f() {\n    err << "x: "\n        << json_str(status, "error") << "\\n";\n}\n'
    problems = gate.check_file("engine/client/agents/a.cpp", src)
    assert len(problems) == 1
    assert "a.cpp:3" in problems[0]
    assert "sanitize_terminal_text" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        ("engine/client/a.cpp", 'void f() { err << top::sanitize_terminal_text(json_str(s, "error")); }\n'),
        ("engine/client/a.cpp", 'void f() { if (json_str(s, "state") == "x") return; }\n'),
        ("engine/client/a.cpp", 'void f() { auto e = json_str(s, "e"); err << e; }\n'),
        ("engine/client/a.cpp", "void f() { err << 1; }\n"),
        ("engine/client/tests/test_a.cpp", 'void f() { err << json_str(s, "e"); }\n'),
        ("engine/server/a.cpp", 'void f() { err << json_str(s, "e"); }\n'),
    ],
)
def test_rule13_allows_sanitized_comparisons_and_other_dirs(rel, src):
    assert gate.check_file(rel, src) == []
