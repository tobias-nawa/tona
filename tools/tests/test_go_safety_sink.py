# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for Rule 13 (discarded sync-sink errors) in go_safety.py and go_safety_sink.py."""

import go_safety
import pytest


@pytest.mark.parametrize(
    ("rel", "call"),
    [
        ("app/internal/documents/db_schema.go", "s.DeadlinesSink.SyncDocumentDeadline(d.ID, t, x, due)"),
        ("app/internal/todos/store.go", "s.sink.UpsertTodo(t)"),
        ("app/internal/schedule/sync.go", "st.SyncThing()"),
    ],
)
def test_rule13_flags_discarded_sync(rel, call):
    problems = go_safety.check_file(rel, f"package x\nfunc f() {{\n\t_ = {call}\n}}\n")
    assert len(problems) == 1
    assert "discarded error" in problems[0]
    assert ":3:" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        (
            "app/internal/documents/db_schema.go",
            "package x\nfunc f() {\n\tif err := s.SyncDocumentDeadline(); err != nil {\n\t}\n}\n",
        ),
        ("app/internal/documents/db_schema.go", "package x\nfunc f() {\n\t_ = rem.RemoveDocumentDeadline(id)\n}\n"),
        ("app/internal/documents/db_schema.go_test.go", "package x\nfunc f() {\n\t_ = s.SyncX()\n}\n"),
        ("app/internal/server/scope.go", "package x\nfunc f() {\n\t_ = s.SyncChat(id)\n}\n"),
    ],
)
def test_rule13_allows_handled_other_calls_tests_and_other_packages(rel, src):
    assert go_safety.check_file(rel, src) == []
