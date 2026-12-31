# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for Rule 5 (JSON parse/value safety) in tools/gates/cpp_safety.py and cpp_safety_json.py."""

import cpp_safety as gate
import pytest


@pytest.mark.parametrize(
    ("rel", "src", "expected"),
    [
        ("engine/client/commands/commands.cpp", "auto j = nlohmann::json::parse(body);\n", "nlohmann::json::parse"),
        ("engine/client/commands/transcribe_cmd.cpp", "auto j = json::parse(body, nullptr, false);\n", "json::parse"),
        ("installer/core/port.cpp", "auto j = ::nlohmann::json::parse(raw);\n", "nlohmann::json::parse"),
        (
            "installer/core/model_fetch.cpp",
            "auto j = nlohmann::ordered_json::parse(raw);\n",
            "nlohmann::ordered_json::parse",
        ),
        ("installer/core/plan.cpp", "auto j = ordered_json::parse(out);\n", "ordered_json::parse"),
    ],
)
def test_rule5_flags_direct_json_parse_in_client_and_installer(rel, src, expected):
    problems = gate.check_file(rel, src)
    assert len(problems) == 1
    assert expected in problems[0]
    assert "tona::safe_json_parse" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        ("engine/client/commands/commands.cpp", "auto j = tona::safe_json_parse(body);\n"),
        ("engine/client/poller.cpp", "auto j = tona::safe_json_parse_or_throw(body);\n"),
        ("installer/core/port.cpp", "auto j = safe_json_parse(raw, 32);\n"),
        ("engine/client/history.cpp", "auto ev = nlohmann::json::parse_event_t::object_start;\n"),
        ("engine/client/history.cpp", "auto x = my_json::parse(raw);\n"),
        (
            "installer/core/model_fetch.cpp",
            '// Avoid nlohmann::json::parse(raw)\nconst char* s = "json::parse(body)";\n',
        ),
        ("engine/client/tests/test_client_api.cpp", "auto j = json::parse(body);\n"),
        ("installer/tests/test_port.cpp", "auto j = nlohmann::json::parse(body);\n"),
        ("engine/server/api.cpp", "auto j = nlohmann::json::parse(body);\n"),
    ],
)
def test_rule5_allows_safe_json_parse_comments_tests_and_other_dirs(rel, src):
    assert gate.check_file(rel, src) == []


def test_rule5_flags_both_parse_and_value_in_one_file():
    src = 'void f(const std::string& raw) {\n    auto j = json::parse(raw);\n    auto s = j.value("k", fn(a, b));\n}\n'
    problems = gate.check_file("engine/client/app.cpp", src)
    assert len(problems) == 2
    assert any("nlohmann::json::value" in p for p in problems)
    assert any("json::parse" in p for p in problems)


def test_rule5_flags_nested_template_json_value():
    src = 'void f(const nlohmann::json& j) { auto v = j.value<std::vector<int>>("k", {}); }\n'
    problems = gate.check_file("engine/client/a.cpp", src)
    assert len(problems) == 1 and "nlohmann::json::value" in problems[0]
