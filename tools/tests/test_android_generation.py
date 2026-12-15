# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for tools/gates/android_generation.py."""

import runpy

import android_generation
import pytest
from conftest import commit_all, write

PREFIX = android_generation.DATA_PREFIX

UNGUARDED = """
suspend fun load(activeClient: TonaClient, state: MutableStateFlow<S>) {
    val r = suspendRunCatching { activeClient.fetch() }
    state.update { it.copy(x = r) }
}
"""
GUARDED = """
suspend fun load(activeClient: TonaClient, state: MutableStateFlow<S>) {
    val gen = engine.currentTransportGeneration()
    val r = suspendRunCatching { activeClient.fetch() }
    if (engine.currentTransportGeneration() != gen) return
    state.update { it.copy(x = r) }
}
"""


def test_unguarded_write_after_call_is_reported():
    problems = android_generation.check_file("f.kt", UNGUARDED)
    assert len(problems) == 1
    assert "load()" in problems[0] and problems[0].startswith("f.kt:2:")


def test_guarded_write_passes():
    assert android_generation.check_file("f.kt", GUARDED) == []


def test_write_before_call_and_call_without_write_pass():
    before = "fun a() {\n    state.update { it }\n    val r = activeClient.fetch()\n}\n"
    only_call = "fun b() {\n    activeClient.fetch()\n}\n"
    assert android_generation.check_file("f.kt", before) == []
    assert android_generation.check_file("f.kt", only_call) == []


def test_state_value_assignment_counts_as_write_but_comparison_does_not():
    assign = "fun a() {\n    activeClient.fetch()\n    state.value = next\n}\n"
    compare = "fun b() {\n    activeClient.fetch()\n    if (state.value == next) return\n}\n"
    assert len(android_generation.check_file("f.kt", assign)) == 1
    assert android_generation.check_file("f.kt", compare) == []


def test_comments_and_strings_are_ignored():
    text = (
        "fun a() {\n"
        "    // activeClient.fetch() then state.update\n"
        "    /* activeClient.x() state.update */\n"
        '    val s = "activeClient.fetch() state.update \\" quote"\n'
        "    val c = 'x'\n"
        '    val raw = """activeClient.fetch() state.update"""\n'
        "}\n"
    )
    assert android_generation.check_file("f.kt", text) == []


def test_unterminated_constructs_do_not_hang():
    for text in ("val a = 1 /* open", "// tail", 'x = """open', 'x = "open\ny', "x = 'a"):
        out = android_generation.strip_noncode(text)
        assert len(out) == len(text) and out.count("\n") == text.count("\n")
        assert "open" not in out and "tail" not in out


def test_functions_without_braced_body_are_skipped():
    expr = "fun a(x: Int) = activeClient.fetch()\nfun b(): Int = 1\n"
    assert android_generation.function_bodies(android_generation.strip_noncode(expr)) == []


def test_generic_extension_and_return_type_functions_are_found():
    text = "fun <T> List<T>.pick(n: Int): Int {\n    return n\n}\n"
    names = [n for n, _, _ in android_generation.function_bodies(text)]
    assert names == ["pick"]


def test_unbalanced_body_is_tolerated():
    assert android_generation.function_bodies("fun a() {\n    x\n") == [("a", 8, 16)]
    assert android_generation.function_bodies("fun a(") == []


def test_main_checks_only_data_files(repo, capsys):
    write(repo, PREFIX + "Bad.kt", UNGUARDED)
    write(repo, PREFIX + "Good.kt", GUARDED)
    write(repo, "other/Skip.kt", UNGUARDED)
    commit_all(repo)
    assert android_generation.main([]) == 1
    err = capsys.readouterr().err
    assert "Bad.kt" in err and "Good.kt" not in err and "Skip.kt" not in err
    assert android_generation.main([PREFIX + "Good.kt"]) == 0
    assert android_generation.main(["other/Skip.kt"]) == 0


def test_main_without_files_fails(repo):
    write(repo, "x.txt", "x")
    commit_all(repo)
    with pytest.raises(SystemExit) as exc:
        android_generation.main([])
    assert exc.value.code == 2


def test_repository_data_sources_are_clean():
    assert android_generation.main([]) == 0


def test_script_entry_point_exits_with_the_gate_status(repo, monkeypatch):
    write(repo, PREFIX + "Good.kt", GUARDED)
    commit_all(repo)
    monkeypatch.setattr("sys.argv", ["android_generation.py", PREFIX + "Good.kt"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(android_generation.__file__, run_name="__main__")
    assert exc.value.code == 0
