# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for Rule 11 (self-referential struct value return guard) in go_safety.py and go_safety_ptr.py."""

import go_safety
import go_safety_ptr as ptr_gate
import pytest
from common import repo_root

SANDBOX_WIN_REL = "app/parse/internal/sandbox/sandbox_windows.go"


def test_rule11_passes_live_sandbox_windows():
    src = (repo_root() / SANDBOX_WIN_REL).read_text(encoding="utf-8")
    assert go_safety.check_file(SANDBOX_WIN_REL, src) == []


def test_rule11_flags_mutated_live_sandbox_windows():
    src = (repo_root() / SANDBOX_WIN_REL).read_text(encoding="utf-8")
    fixed = "func untrustedMandatoryLabel() *mandatoryLabelBuf {\n\tbuf := &mandatoryLabelBuf{"
    broken = "func untrustedMandatoryLabel() mandatoryLabelBuf {\n\tbuf := mandatoryLabelBuf{"
    assert fixed in src
    mutated = src.replace(fixed, broken, 1)
    problems = go_safety.check_file(SANDBOX_WIN_REL, mutated)
    assert len(problems) == 1, f"expected 1 violation, got: {problems}"
    assert "self-referential struct 'buf' by value" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src", "expected_var"),
    [
        (
            SANDBOX_WIN_REL,
            (
                "package sandbox\n"
                "func build() labelBuf {\n"
                "\tbuf := labelBuf{}\n"
                "\tbuf.Label.Sid = &buf.Sid\n"
                "\treturn buf\n"
                "}\n"
            ),
            "buf",
        ),
        (
            "app/internal/extract/layout.go",
            ("package extract\nfunc build() node {\n\tvar n node\n\tn.Self = &n\n\treturn n\n}\n"),
            "n",
        ),
        (
            "app/internal/server/helper.go",
            (
                "package server\n"
                "func build() (buf, error) {\n"
                "\tvar b = buf{}\n"
                "\tb.Ptr = unsafe.Pointer(&b.Data[0])\n"
                "\treturn b, nil\n"
                "}\n"
            ),
            "b",
        ),
        (
            "app/internal/server/helper.go",
            (
                "package server\n"
                "func (s *Svc) Make[T any](x T) (int, buf) {\n"
                "\tvar b buf\n"
                "\tb.Addr = uintptr(unsafe.Pointer(&b.Raw))\n"
                "\treturn wrap(1, 2), b\n"
                "}\n"
            ),
            "b",
        ),
        (
            "app/parse/internal/sandbox/helper.go",
            ("package sandbox\nfunc build() (a, out labelBuf) {\n\tout.Label.Sid = &out.Sid\n\treturn\n}\n"),
            "out",
        ),
        (
            "app/parse/internal/sandbox/helper.go",
            (
                "package sandbox\n"
                "func build() labelBuf {\n"
                "\tbuf := &labelBuf{}\n"
                "\tbuf.Label.Sid = &buf.Sid\n"
                "\treturn *buf\n"
                "}\n"
            ),
            "buf",
        ),
        (
            "app/internal/server/helper.go",
            (
                "package server\n"
                "func build(b labelBuf) any {\n"
                "\tb.Label.Sid = &b.Sid\n"
                "\tb.Label.Alt = &b.Sid\n"
                "\treturn b\n"
                "}\n"
            ),
            "b",
        ),
        (
            "app/internal/server/helper.go",
            (
                "package server\n"
                "func outer() func() labelBuf {\n"
                "\treturn func() labelBuf {\n"
                "\t\tb := labelBuf{}\n"
                "\t\tb.Label.Sid = &b.Sid\n"
                "\t\treturn b\n"
                "\t}\n"
                "}\n"
            ),
            "b",
        ),
    ],
)
def test_rule11_flags_self_referential_value_returns(rel, src, expected_var):
    problems = go_safety.check_file(rel, src)
    assert len(problems) == 1, f"expected 1 violation for {rel}, got: {problems}"
    assert f"'{expected_var}'" in problems[0]


def test_rule11_deduplicates_repeated_var_in_single_return():
    src = "package sandbox\nfunc dup() (labelBuf, labelBuf) {\n\tb := labelBuf{}\n\tb.P = &b.X\n\treturn b, b\n}\n"
    problems = go_safety.check_file(SANDBOX_WIN_REL, src)
    assert len(problems) == 1
    assert "'b'" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        (
            SANDBOX_WIN_REL,
            (
                "package sandbox\n"
                "func okPtr() *labelBuf {\n"
                "\tbuf := &labelBuf{}\n"
                "\tbuf.Label.Sid = &buf.Sid\n"
                "\treturn buf\n"
                "}\n"
            ),
        ),
        (
            SANDBOX_WIN_REL,
            (
                "package sandbox\n"
                "func okNew() any {\n"
                "\tbuf := new(labelBuf)\n"
                "\tbuf.Label.Sid = &buf.Sid\n"
                "\treturn buf\n"
                "}\n"
            ),
        ),
        (
            SANDBOX_WIN_REL,
            (
                "package sandbox\n"
                "func okVarPtr() any {\n"
                "\tvar buf = &labelBuf{}\n"
                "\tbuf.Label.Sid = &buf.Sid\n"
                "\treturn buf\n"
                "}\n"
            ),
        ),
        (
            SANDBOX_WIN_REL,
            ("package sandbox\nfunc okParamPtr(buf *labelBuf) any {\n\tbuf.Label.Sid = &buf.Sid\n\treturn buf\n}\n"),
        ),
        (
            SANDBOX_WIN_REL,
            (
                "package sandbox\n"
                "func okAddrReturn() *labelBuf {\n"
                "\tvar buf labelBuf\n"
                "\tbuf.Label.Sid = &buf.Sid\n"
                "\treturn &buf\n"
                "}\n"
            ),
        ),
        (
            SANDBOX_WIN_REL,
            (
                "package sandbox\n"
                "func okNamedPtr() (buf *labelBuf) {\n"
                "\tbuf = &labelBuf{}\n"
                "\tbuf.Label.Sid = &buf.Sid\n"
                "\treturn\n"
                "}\n"
            ),
        ),
        (
            "app/internal/server/helper.go",
            (
                "package server\n"
                "type Iface interface {\n"
                "\tBuild() labelBuf\n"
                "}\n"
                "func okFuncType() func() int {\n"
                "\tf := func(x int) func() int { return nil }\n"
                "\t_ = f\n"
                "\tvar a, b labelBuf\n"
                "\ta.P = &b.X\n"
                "\tif a.P == &a.X {\n"
                "\t\treturn nil\n"
                "\t}\n"
                "\treturn nil\n"
                "}\n"
                "func okVoid() {\n"
                "\tvar b labelBuf\n"
                "\tb.P = &b.X\n"
                "\treturn\n"
                "}\n"
            ),
        ),
        (
            "app/internal/server/helper.go",
            (
                "package server\n"
                "func okNoAmpersand() int { return 1 }\n"
                "func okMultiUnnamed() (int, func() int) {\n"
                "\tvar b labelBuf\n"
                "\tb.P = &b.X\n"
                "\treturn 0, nil\n"
                "}\n"
            ),
        ),
        (
            SANDBOX_WIN_REL,
            (
                "package sandbox\n"
                "func okCommentAndString() labelBuf {\n"
                "\tvar buf labelBuf\n"
                "\t// buf.Label.Sid = &buf.Sid\n"
                '\t_ = "buf.Label.Sid = &buf.Sid"\n'
                "\treturn buf\n"
                "}\n"
            ),
        ),
        (
            "app/parse/internal/sandbox/sandbox_windows_test.go",
            "package sandbox\nfunc TestB() labelBuf { b := labelBuf{}; b.P = &b.X; return b }\n",
        ),
        (
            "tools/other/main.go",
            "package main\nfunc b() labelBuf { b := labelBuf{}; b.P = &b.X; return b }\n",
        ),
    ],
)
def test_rule11_allows_pointers_other_vars_comments_and_tests(rel, src):
    assert go_safety.check_file(rel, src) == []


def test_rule11_helper_edge_cases():
    # Cover signature edge cases in go_safety_ptr.
    assert ptr_gate._extract_return_spec("no_parens", go_safety._find_matching_delim) == ""
    assert ptr_gate._extract_return_spec("(x int) func() int", go_safety._find_matching_delim) == "func() int"
    assert ptr_gate._parse_returns("") == ([], {})
    assert ptr_gate._parse_returns("(int, func() int)") == (["int", "func() int"], {})
    assert (
        ptr_gate._collect_all_funcs("type F func(int)", go_safety._find_func_body_brace, go_safety._find_matching_delim)
        == []
    )
