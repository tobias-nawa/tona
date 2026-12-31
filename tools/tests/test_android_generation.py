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


def test_expression_body_functions_are_found_and_unbodied_ones_skipped():
    code = android_generation.strip_noncode("fun a(x: Int) = foo(x)\nfun b(): Int = 1\nfun c(x: Int)\n")
    found = android_generation.function_bodies(code)
    assert [(f.name, f.predicate) for f in found] == [("a", True), ("b", False)]


def test_expression_body_continues_over_operator_lines_and_brackets():
    code = "fun a() = x ||\n    y\n    && z\nfun b() = foo(\n    1,\n)\nval after = 1\n"
    first, second = android_generation.function_bodies(code)
    assert code[first.start : first.end].split() == ["x", "||", "y", "&&", "z"]
    assert code[second.start : second.end].split() == ["foo(", "1,", ")"]


def test_expression_body_without_trailing_newline_runs_to_the_end():
    (only,) = android_generation.function_bodies("fun a() = x")
    assert only.end == len("fun a() = x")


def test_generic_extension_and_return_type_functions_are_found():
    text = "fun <T> List<T>.pick(n: Int): Boolean {\n    return n\n}\n"
    assert [(f.name, f.predicate) for f in android_generation.function_bodies(text)] == [("pick", True)]


def test_unbalanced_body_is_tolerated():
    (f,) = android_generation.function_bodies("fun a() {\n    x\n")
    assert (f.name, f.start, f.end) == ("a", 8, 16)
    assert android_generation.function_bodies("fun a(") == []


def helper_file(extra: str = "") -> str:
    return (
        "fun isFresh(g: Long): Boolean = host.isCurrentSession(g)\n"
        "fun isLive(g: Long): Boolean {\n    return isFresh(g) && !stopped\n}\n" + extra
    )


CALLER = """
suspend fun load(host: Host, gen: Long) {
    val r = suspendRunCatching { activeClient.fetch() }
    if (!CHECK) return
    host.state.update { it.copy(x = r) }
}
"""


def test_helper_call_counts_as_check():
    assert android_generation.check_file("f.kt", helper_file(CALLER.replace("CHECK", "isFresh(gen)"))) == []


def test_transitive_helper_counts_as_check():
    assert android_generation.check_file("f.kt", helper_file(CALLER.replace("CHECK", "isLive(gen)"))) == []


def test_helper_from_another_file_counts():
    helpers = android_generation.discover_helpers({"a.kt": helper_file()})
    assert android_generation.check_file("f.kt", CALLER.replace("CHECK", "isLive(gen)"), helpers) == []
    assert len(android_generation.check_file("f.kt", CALLER.replace("CHECK", "isLive(gen)"), set())) == 1


def test_local_expression_predicate_counts_and_non_predicates_do_not():
    local = (
        "suspend fun load(host: Host) {\n"
        "    fun stale() = isSessionWriteBlocked() || !host.isCurrentSession(g) ||\n"
        "        syncEngine.currentTransportGeneration() != t\n"
        "    val r = suspendRunCatching { activeClient.fetch() }\n"
        "    if (stale()) return\n"
        "    host.state.update { it }\n}\n"
    )
    assert android_generation.check_file("f.kt", local) == []
    writer = "fun reset() = host.state.update { host.isCurrentSession(1) }\n" + CALLER.replace("CHECK", "reset()")
    assert len(android_generation.check_file("f.kt", writer)) == 1
    unit = "fun note(g: Long) { host.isCurrentSession(g) }\n" + CALLER.replace("CHECK", "note(gen)")
    assert len(android_generation.check_file("f.kt", unit)) == 1


def test_helper_without_a_guard_is_no_helper():
    plain = "fun ok(): Boolean = true\n" + CALLER.replace("CHECK", "ok()")
    assert len(android_generation.check_file("f.kt", plain)) == 1


def test_definition_of_a_helper_is_not_a_call():
    text = helper_file("fun again(): Boolean = true\n")
    assert android_generation.discover_helpers({"f.kt": text}) == {"isFresh", "isLive"}


@pytest.mark.parametrize(
    "guard",
    [
        "if (!host.isCurrentSession(gen)) return",
        "if (host.sessionGeneration != gen) return",
        "val x = value ?: return\n    if (syncEngine.currentSyncMutationGeneration() != g) return",
    ],
)
def test_guard_shapes(guard):
    text = f"suspend fun f() {{\n    activeClient.fetch()\n    {guard}\n    state.update {{ it }}\n}}\n"
    assert android_generation.check_file("f.kt", text) == []


def test_same_line_capture_and_closed_guard_block_are_reported():
    same_line = "suspend fun f() {\n    val g = host.sessionGeneration; state.update { it }\n}\n"
    same_line_after_call = (
        "suspend fun f() {\n    activeClient.fetch()\n    val g = host.sessionGeneration; state.update { it }\n}\n"
    )
    assert len(android_generation.check_file("f.kt", same_line_after_call)) == 1
    assert android_generation.check_file("f.kt", same_line) == []
    scoped_ok = "suspend fun f() {\n    activeClient.fetch()\n    if (isCurrent()) { host.state.update { it } }\n}\n"
    assert android_generation.check_file("f.kt", scoped_ok) == []
    closed_empty = "suspend fun f() {\n    val r = host.client.fetch(); if (isCurrent(g)) { } state.update { it }\n}\n"
    assert len(android_generation.check_file("f.kt", closed_empty)) == 1
    else_write = (
        "suspend fun f() {\n    activeClient.fetch()\n"
        "    if (isCurrent(g)) { state.update { it } } else { state.update { it } }\n}\n"
    )
    assert len(android_generation.check_file("f.kt", else_write)) == 1


def test_check_before_the_call_does_not_count():
    text = (
        "suspend fun f() {\n    if (!host.isCurrentSession(gen)) return\n    val r = activeClient.fetch()\n"
        "    state.update { it }\n}\n"
    )
    assert len(android_generation.check_file("f.kt", text)) == 1


def test_capturing_a_generation_is_not_a_check():
    text = (
        "suspend fun f() {\n    activeClient.fetch()\n    val g = host.sessionGeneration\n"
        "    val t = syncEngine.currentTransportGeneration()\n    state.update { it }\n}\n"
    )
    assert len(android_generation.check_file("f.kt", text)) == 1


def test_check_in_another_function_does_not_count():
    text = (
        "fun other() { if (!host.isCurrentSession(1)) return }\n"
        "suspend fun f() {\n    activeClient.fetch()\n    state.update { it }\n}\n"
    )
    assert len(android_generation.check_file("f.kt", text)) == 1


def test_a_second_call_needs_its_own_check():
    text = (
        "suspend fun f() {\n    activeClient.a()\n    if (!isCurrent()) return\n    activeClient.b()\n"
        "    state.update { it }\n}\n"
    )
    assert len(android_generation.check_file("f.kt", text)) == 1


@pytest.mark.parametrize(
    "call",
    [
        "client.fetch()",
        "host.client?.fetch()",
        "host.client!!.fetch()",
        "live.fetch()",
        "fromHost.fetch()",
    ],
)
def test_other_client_entry_points_count_as_calls(call):
    text = (
        "suspend fun f(client: TonaClient) {\n    val live: TonaClient = make()\n    val fromHost = host.client\n"
        f"    {call}\n    state.update {{ it }}\n}}\n"
    )
    assert len(android_generation.check_file("f.kt", text)) == 1


def test_calls_on_unrelated_receivers_are_not_server_calls():
    text = "suspend fun f(other: Thing) {\n    other.fetch()\n    val c = host.client\n    state.update { it }\n}\n"
    assert android_generation.check_file("f.kt", text) == []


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
