# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
from pathlib import Path

import ios_alert_lock as gate
import pytest

REPO = Path(__file__).resolve().parents[2]


def test_unlocked_binding_is_flagged():
    src = ".alert(\n    title,\n    isPresented: Binding(get: { x != nil }, set: { _ in })\n) { }\n"
    problems = gate.check_text("R.swift", src)
    assert problems == ["R.swift:1: `alert` binding does not check `isLocked`"]


def test_locked_check_passes_for_every_modifier():
    for mod in ("alert", "confirmationDialog", "sheet", "fullScreenCover"):
        src = f".{mod}(isPresented: Binding(get: {{ !appState.lockManager.isLocked && x }}, set: {{ _ in }})) {{ }}\n"
        assert gate.check_text("R.swift", src) == []


def test_allow_comment_same_line_and_previous_line():
    assert gate.check_text("R.swift", ".sheet(isPresented: $a) { } // ios-alert-lock: allow\n") == []
    assert gate.check_text("R.swift", "// ios-alert-lock: allow\n.sheet(isPresented: $a) { }\n") == []


def test_lock_word_in_comment_or_string_does_not_count():
    src = '.alert("isLocked", isPresented: $a) { } // isLocked\n'
    assert len(gate.check_text("R.swift", src)) == 1


def test_nested_parens_and_unterminated_call():
    assert gate.check_text("R.swift", ".alert(t, isPresented: f(g(!isLocked)))\n") == []
    assert len(gate.check_text("R.swift", ".alert(t, isPresented: f(\n")) == 1


def test_main_passes_on_repo(monkeypatch, capsys):
    monkeypatch.chdir(REPO)
    assert gate.main() == 0
    assert "ok" in capsys.readouterr().out


def test_main_fails_when_file_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "ROOT_VIEWS", (str(tmp_path / "none.swift"),))
    with pytest.raises(SystemExit) as e:
        gate.main()
    assert e.value.code == 2


def test_main_reports_violation(monkeypatch, tmp_path, capsys):
    f = tmp_path / "R.swift"
    f.write_text(".alert(t, isPresented: $a) { }\n")
    monkeypatch.setattr(gate, "ROOT_VIEWS", (str(f),))
    assert gate.main() == 1
