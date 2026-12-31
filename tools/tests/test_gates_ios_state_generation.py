# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import ios_state_generation as gate
import pytest
from conftest import write

DECL = "@Published var chats: [Int] = []\n@Published var searchHits: [Int] = []\n"


def run(body: str, extra: str = "") -> list[str]:
    """Violations of one view model whose members are `body`; `extra` is a second file of the same directory."""
    texts = {"a.swift": f"final class VM {{\n{DECL}{body}\n}}\n"}
    if extra:
        texts["b.swift"] = extra
    return gate.check_texts(texts)


STALE = """
    func search() async {
        let gen = sessionGeneration
        let hits = try await client.search(query: "x")
        searchHits = hits
    }
"""

GUARDED = """
    func search() async {
        let gen = sessionGeneration
        let hits = try await client.search(query: "x")
        guard sessionGeneration == gen else { return }
        searchHits = hits
    }
"""


def test_write_after_network_await_without_check_fails():
    found = run(STALE)
    assert len(found) == 1
    assert "`search` writes state after the network await at line 7" in found[0]
    assert found[0].startswith("a.swift:8:")


def test_generation_check_between_await_and_write_passes():
    assert run(GUARDED) == []


def test_check_before_the_await_does_not_count():
    body = """
    func f() async {
        let gen = sessionGeneration
        guard sessionGeneration == gen else { return }
        let x = try await client.get()
        chats = x
    }
"""
    assert len(run(body)) == 1


def test_check_in_another_function_does_not_count():
    body = """
    func other() { guard sessionGeneration == 1 else { return } }
    func f() async {
        let x = try await client.get()
        chats = x
    }
"""
    assert len(run(body)) == 1


def test_check_on_the_await_line_counts():
    body = """
    func f() async {
        guard selectionGeneration == gen, let x = try? await client.get() else { return }
        chats = x
    }
"""
    assert run(body) == []


def helper(name: str, check: str = "sessionGeneration == gen") -> str:
    return f"    private func {name}(_ gen: UInt64) -> Bool {{ {check} }}\n"


CALLER = """
    func f() async {
        let x = try await client.get()
        guard HELPER(gen) else { return }
        chats = x
    }
"""


def test_helper_call_counts_as_check():
    assert run(helper("isFresh") + CALLER.replace("HELPER", "isFresh")) == []


def test_transitive_helper_counts_as_check():
    body = helper("inner") + helper("outer", "inner(gen) && !Task.isCancelled") + CALLER.replace("HELPER", "outer")
    assert run(body) == []


def test_helper_defined_in_an_extension_of_another_file_counts():
    extra = "extension VM {\n" + helper("isFresh") + "}\n"
    assert run(CALLER.replace("HELPER", "isFresh"), extra) == []


def test_helper_of_another_type_does_not_count():
    extra = "final class Other {\n" + helper("isFresh") + "}\n"
    assert len(run(CALLER.replace("HELPER", "isFresh"), extra)) == 1


def test_function_without_a_generation_comparison_is_no_helper():
    body = helper("isFresh", "true") + CALLER.replace("HELPER", "isFresh")
    assert len(run(body)) == 1


def test_helper_must_return_bool():
    body = "    func note(_ gen: UInt64) { _ = sessionGeneration == gen }\n" + CALLER.replace("HELPER", "note")
    assert len(run(body)) == 1


def test_comparison_with_generation_on_the_right_counts():
    assert run(helper("canMutate", "expected != sessionGeneration") + CALLER.replace("HELPER", "canMutate")) == []


def test_multiline_signature_returning_bool_is_a_helper():
    body = (
        "    private func isFresh(\n        _ gen: UInt64\n    ) -> Bool {\n        sessionGeneration == gen\n    }\n"
        + CALLER.replace("HELPER", "isFresh")
    )
    assert run(body) == []


def test_helpers_of_free_functions_count():
    src = (
        "func isFresh() -> Bool { sessionGeneration == 1 }\n"
        "func f() async {\n"
        "    let x = await client.get()\n"
        "    guard isFresh() else { return }\n"
        "    chats = x\n"
        "}\n"
    )
    assert gate.check_texts({"a.swift": DECL + src}) == []


@pytest.mark.parametrize(
    "write_line", ["chats.append(x)", "self.chats = x", "self?.chats = x", "chats[0] = x", "chats += x"]
)
def test_all_write_forms_are_detected(write_line):
    assert len(run(f"    func f() async {{\n        let x = await client.get()\n        {write_line}\n    }}")) == 1


def test_one_line_closure_write_is_detected():
    body = "    func f() async {\n        let x = await client.get()\n        await MainActor.run { chats = x }\n    }"
    assert len(run(body)) == 1


def test_local_variable_and_comparison_are_not_writes():
    body = (
        "    func f() async {\n"
        "        let x = await client.get()\n"
        "        let chats2 = x\n"
        "        if chats == x { return }\n"
        "    }"
    )
    assert run(body) == []


def test_comments_and_strings_do_not_trigger():
    body = (
        "    func f() async {\n"
        "        let x = await client.get()\n"
        "        // chats = x\n"
        '        log("chats = x")\n'
        "    }"
    )
    assert run(body) == []


def test_function_without_network_await_is_ignored():
    assert run("    func f() {\n        chats = []\n    }") == []


def test_await_in_one_function_does_not_leak_into_the_next():
    assert (
        run("    func a() async {\n        _ = await client.get()\n    }\n    func b() {\n        chats = []\n    }")
        == []
    )


def test_unterminated_function_is_scanned_to_the_end():
    src = DECL + "func f() async {\n    let x = await client.get()\n    chats = x\n"
    assert len(gate.check_texts({"a.swift": src})) == 1


def test_no_published_names_means_nothing_to_check():
    assert gate.check_texts({"a.swift": "func f() async {\n    let x = await client.get()\n    chats = x\n}\n"}) == []


def test_published_names_are_collected_across_modifiers():
    text = "@Published public var a = 1\n@Published var b = 2\n@Published public private(set) var c = 3\n"
    assert set(gate.PUBLISHED_RE.findall(text)) == {"a", "b", "c"}


@pytest.mark.parametrize(
    "decl",
    [
        "let api: TonaClientProtocol",
        "var api: TonaHTTPClient?",
        "let api: any TonaClientProtocol",
        "let api = TonaHTTPClient(url: u)",
        "if let api = other as? TonaHTTPClient {}",
    ],
)
def test_other_client_variables_count_as_network_awaits(decl):
    body = f"    {decl}\n    func f() async {{\n        let x = await api.get()\n        chats = x\n    }}"
    assert len(run(body)) == 1


def test_awaits_on_unrelated_objects_are_not_network():
    assert run("    func f() async {\n        let x = await api.get()\n        chats = x\n    }") == []


def test_store_await_with_bound_result_counts():
    body = "    func f() async {\n        let x = await offlineStore.load()\n        chats = x\n    }"
    assert len(run(body)) == 1


def test_store_await_that_discards_its_result_does_not_count():
    body = "    func f() async {\n        try? await offlineStore.evict(id: 1)\n        chats = []\n    }"
    assert run(body) == []


def test_store_await_in_a_condition_counts():
    body = (
        "    func f() async {\n"
        "        if await offlineStore.load() != nil {\n"
        "            visible = 1\n"
        "        }\n"
        "        chats = []\n"
        "    }"
    )
    assert len(run(body)) == 1
    body = (
        "    func f() async {\n"
        "        if a {\n"
        "        } else if await offlineStore.load() != nil {\n"
        "        }\n"
        "        chats = []\n"
        "    }"
    )
    assert len(run(body)) == 1


def test_store_generation_check_that_only_guards_its_own_block_leaves_the_write_open():
    body = """
    func f() async {
        if await offlineStore.syncMutationGeneration != syncGen {
            hits = await offlineStore.filter(hits)
            guard sessionGeneration == gen else { return }
        }
        searchHits = hits
    }
"""
    found = run(body)
    assert len(found) == 1 and "await at line 6" in found[0]


def test_await_and_check_inside_the_same_closed_block_resolve():
    body = """
    func f() async {
        if cond {
            hits = await offlineStore.filter(hits)
            guard sessionGeneration == gen else { return }
        }
        searchHits = hits
    }
"""
    assert run(body) == []


def test_await_in_a_closed_block_without_check_stays_open():
    body = """
    func f() async {
        if cond {
            hits = await offlineStore.filter(hits)
        }
        searchHits = hits
    }
"""
    assert len(run(body)) == 1


def test_check_that_opens_a_block_covers_that_block_only():
    inside = (
        "    func f() async {\n"
        "        let x = await client.get()\n"
        "        if sessionGeneration == gen {\n"
        "            chats = x\n"
        "        }\n"
        "    }"
    )
    outside = inside.replace("        }\n    }", "        }\n        searchHits = x\n    }")
    else_branch = inside.replace("        }\n    }", "        } else {\n            chats = []\n        }\n    }")
    assert run(inside) == []
    assert len(run(outside)) == 1
    assert len(run(else_branch)) == 1


def test_multiline_exit_block_covers_the_rest():
    body = (
        "    func f() async {\n"
        "        let x = await client.get()\n"
        "        if sessionGeneration != gen {\n"
        "            return\n"
        "        }\n"
        "        chats = x\n"
        "    }"
    )
    assert run(body) == []


def test_multiline_guard_covers_the_rest():
    body = (
        "    func f() async {\n"
        "        let x = await client.get()\n"
        "        guard sessionGeneration == gen else {\n"
        "            return\n"
        "        }\n"
        "        chats = x\n"
        "    }"
    )
    assert run(body) == []


def test_non_exit_block_ends_at_its_brace_at_end_of_file():
    body = "    func f() async {\n        let x = await client.get()\n        if sessionGeneration != gen {"
    assert run(body) == []


def test_a_second_await_needs_its_own_check():
    body = """
    func f() async {
        let x = await client.get()
        guard sessionGeneration == gen else { return }
        let y = await client.more()
        chats = y
    }
"""
    assert len(run(body)) == 1


def test_main_reports_files_and_violations(tmp_path, monkeypatch, capsys):
    write(tmp_path, "mobile/ios/Sources/TonaApp/State/VM.swift", DECL + STALE)
    write(tmp_path, "mobile/ios/Sources/TonaApp/Views/Other.swift", DECL + STALE)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        gate,
        "tracked_files",
        lambda _suffixes: [
            "mobile/ios/Sources/TonaApp/State/VM.swift",
            "mobile/ios/Sources/TonaApp/Views/Other.swift",
        ],
    )
    assert gate.state_generation() == 1
    err = capsys.readouterr().err
    assert "State/VM.swift:7" in err
    assert "Views/Other.swift" not in err
    assert "`isSearchCurrent(...)`" in err


def test_main_passes_on_guarded_code(tmp_path, monkeypatch, capsys):
    write(tmp_path, "mobile/ios/Sources/TonaApp/State/VM.swift", DECL + GUARDED)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gate, "tracked_files", lambda _suffixes: ["mobile/ios/Sources/TonaApp/State/VM.swift"])
    assert gate.state_generation() == 0
    assert "ok (1 checked)" in capsys.readouterr().out


def test_main_fails_when_no_state_files_exist(monkeypatch):
    monkeypatch.setattr(gate, "tracked_files", lambda _suffixes: [])
    with pytest.raises(SystemExit) as exc:
        gate.state_generation()
    assert exc.value.code == 2


def test_repository_state_sources_are_clean():
    assert gate.main() == 0


def test_main_runs_the_root_view_lock_check_too(monkeypatch):
    monkeypatch.setattr(gate.ios_alert_lock, "main", lambda: 1)
    monkeypatch.setattr(gate, "state_generation", lambda: 0)
    assert gate.main() == 1
