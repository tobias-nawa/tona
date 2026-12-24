# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for tools/gates/cpp_safety_rangefor.py (through cpp_safety.check_file)."""

import cpp_safety as gate
import pytest


@pytest.mark.parametrize(
    "range_expr",
    [
        'json::parse(whole->body)["choices"][0]["content"]',
        'answer(cli.Get("/a(b", hdr), 200)["projects"]',
        'json::parse(text).at("items")',
        "load(path).items()",
        "ns::load(path).entries.front()",
    ],
)
@pytest.mark.parametrize("rel", ["engine/server/a.cpp", "engine/server/tests/test_a.cpp", "installer/core/a.cpp"])
def test_flags_a_part_of_a_temporary(rel, range_expr):
    found = gate.check_file(rel, f"void f() {{\n    for (const auto& t : {range_expr}) use(t);\n}}\n")
    problems = [p for p in found if "range-for" in p]  # rule 5 also has a word on json::parse in the installer
    assert len(problems) == 1
    assert f"{rel}:2" in problems[0]
    assert "GCC 14" in problems[0]


@pytest.mark.parametrize(
    "loop",
    [
        'const json j = parse(b); for (auto& t : j["choices"]) use(t);',
        "for (const auto& t : entries(p)) use(t);",  # the temporary is the range
        "for (const auto& t : must(p).entries) use(t);",  # a data member keeps the whole temporary
        "for (const auto& t : model.gguf().tensors()) use(t);",
        'for (auto& [k, v] : j.at("a").items()) use(k);',
        'for (auto& t : std::as_const(j)["a"]) use(t);',
        'for (const auto& t : parse(in).value("a", json::array())) use(t);',
        "for (int i = cond ? f(1)[0] : 2; i < 3; i++) use(i);",
        '// for (auto& t : parse(b)["a"])',
    ],
)
def test_allows_what_lives_long_enough(loop):
    problems = gate.check_file("engine/server/tests/test_a.cpp", f"void f() {{\n    {loop}\n}}\n")
    assert [p for p in problems if "range-for" in p] == []
