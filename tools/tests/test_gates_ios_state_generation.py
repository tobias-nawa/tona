# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import ios_state_generation as gate
import pytest
from conftest import write

PUBLISHED = {"searchHits", "chats"}

STALE = """
final class VM {
    @Published var searchHits: [Int] = []
    func search() async {
        let gen = sessionGeneration
        let hits = try await client.search(query: "x")
        searchHits = hits
    }
}
"""

GUARDED = """
final class VM {
    func search() async {
        let gen = sessionGeneration
        let hits = try await client.search(query: "x")
        guard sessionGeneration == gen else { return }
        searchHits = hits
    }
}
"""


def test_write_after_network_await_without_check_fails():
    found = gate.check_source("State/VM.swift", STALE, PUBLISHED)
    assert len(found) == 1
    assert "`search` writes state after the network await at line 6" in found[0]
    assert found[0].startswith("State/VM.swift:7:")


def test_generation_check_between_await_and_write_passes():
    assert gate.check_source("State/VM.swift", GUARDED, PUBLISHED) == []


@pytest.mark.parametrize(
    "check", ["isSearchCurrent(session: gen, query: q)", "isCurrentSelection(gen)", "isCurrent(g, path: p)"]
)
def test_helper_checks_count(check):
    src = (
        "func f() async {\n    let x = try await client.get()\n"
        f"    guard {check} else {{ return }}\n    chats = x\n}}\n"
    )
    assert gate.check_source("a.swift", src, PUBLISHED) == []


def test_check_on_the_await_line_counts():
    src = (
        "func f() async {\n"
        "    guard selectionGeneration == gen, let x = try? await client.get() else { return }\n"
        "    chats = x\n}\n"
    )
    assert gate.check_source("a.swift", src, PUBLISHED) == []


@pytest.mark.parametrize(
    "write_line", ["chats.append(x)", "self.chats = x", "chats[0] = x", "chats += x", "chats.removeAll { $0 == x }"]
)
def test_all_write_forms_are_detected(write_line):
    src = f"func f() async {{\n    let x = await client.get()\n    {write_line}\n}}\n"
    assert len(gate.check_source("a.swift", src, PUBLISHED)) == 1


def test_local_variable_and_comparison_are_not_writes():
    src = "func f() async {\n    let x = await client.get()\n    let chats2 = x\n    if chats == x { return }\n}\n"
    assert gate.check_source("a.swift", src, PUBLISHED) == []


def test_comments_and_strings_do_not_trigger():
    src = 'func f() async {\n    let x = await client.get()\n    // chats = x\n    log("chats = x")\n}\n'
    assert gate.check_source("a.swift", src, PUBLISHED) == []


def test_function_without_network_await_is_ignored():
    assert gate.check_source("a.swift", "func f() {\n    chats = []\n}\n", PUBLISHED) == []


def test_await_in_one_function_does_not_leak_into_the_next():
    src = "func a() async {\n    _ = await client.get()\n}\nfunc b() {\n    chats = []\n}\n"
    assert gate.check_source("a.swift", src, PUBLISHED) == []


def test_unterminated_function_is_scanned_to_the_end():
    src = "func f() async {\n    let x = await client.get()\n    chats = x\n"
    assert len(gate.check_source("a.swift", src, PUBLISHED)) == 1


def test_no_published_names_means_nothing_to_check():
    assert gate.check_source("a.swift", STALE, set()) == []


def test_published_names_are_collected_across_modifiers():
    text = "@Published public var a = 1\n@Published var b = 2\n@Published public private(set) var c = 3\n"
    assert set(gate.PUBLISHED_RE.findall(text)) == {"a", "b", "c"}


def test_main_reports_files_and_violations(tmp_path, monkeypatch, capsys):
    write(tmp_path, "mobile/ios/Sources/TonaApp/State/VM.swift", STALE)
    write(tmp_path, "mobile/ios/Sources/TonaApp/Views/Other.swift", STALE)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        gate,
        "tracked_files",
        lambda _suffixes: [
            "mobile/ios/Sources/TonaApp/State/VM.swift",
            "mobile/ios/Sources/TonaApp/Views/Other.swift",
        ],
    )
    assert gate.main() == 1
    err = capsys.readouterr().err
    assert "State/VM.swift:7" in err
    assert "Views/Other.swift" not in err


def test_main_passes_on_guarded_code(tmp_path, monkeypatch, capsys):
    write(tmp_path, "mobile/ios/Sources/TonaApp/State/VM.swift", "@Published var searchHits = 1\n" + GUARDED)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gate, "tracked_files", lambda _suffixes: ["mobile/ios/Sources/TonaApp/State/VM.swift"])
    assert gate.main() == 0
    assert "ok (1 checked)" in capsys.readouterr().out


def test_main_fails_when_no_state_files_exist(monkeypatch):
    monkeypatch.setattr(gate, "tracked_files", lambda _suffixes: [])
    with pytest.raises(SystemExit) as exc:
        gate.main()
    assert exc.value.code == 2
