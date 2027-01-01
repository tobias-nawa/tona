# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for tools/gates/dead_code.py."""

import dead_code
from conftest import commit_all, write


def test_orphaned_header_detected_and_referenced_passes(repo):
    write(repo, "engine/core/orphan.h", "#pragma once\nint x = 1;\n")
    write(repo, "engine/core/used.h", "#pragma once\nint used_fn();\n")
    write(repo, "engine/core/main.cpp", '#include "core/used.h"\nint main() { return used_fn(); }\n')
    commit_all(repo)

    problems, _ = dead_code.check_repo(repo)
    assert any("engine/core/orphan.h:1: orphaned header" in p for p in problems)
    assert not any("used.h" in p for p in problems)


def test_unreferenced_cpp_function_detected(repo):
    write(
        repo,
        "engine/core/helpers.cpp",
        "namespace tona {\n"
        "static int never_called(int x) { return x + 1; }\n"
        "static int called_helper(int x) { return x * 2; }\n"
        "int main() { return called_helper(3); }\n"
        "} // namespace tona\n",
    )
    commit_all(repo)

    problems, _ = dead_code.check_repo(repo)
    assert any("never_called" in p for p in problems)
    assert not any("called_helper" in p for p in problems)
    assert not any("main" in p for p in problems)


def test_cpp_constructor_attr_and_multiline_macro_not_flagged(repo):
    write(
        repo,
        "engine/core/init.cpp",
        "#define MY_MACRO(x) \\\n"
        "  do { \\\n"
        "    helper_call(x); \\\n"
        "  } while (0)\n"
        "__attribute__((constructor)) void startup_hook() {}\n",
    )
    commit_all(repo)

    problems, _ = dead_code.check_repo(repo)
    assert problems == []


def test_unreferenced_go_function_detected_and_hooks_allowed(repo):
    write(
        repo,
        "app/internal/sample/sample.go",
        "package sample\n"
        "type S struct{}\n"
        "func init() {}\n"
        'func (S) String() string { return "s" }\n'
        "// deadHelper is only mentioned in its own doc comment.\n"
        "func deadHelper() int { return 1 }\n"
        "func liveHelper() int { return 2 }\n"
        "func main() { _ = liveHelper() }\n",
    )
    commit_all(repo)

    problems, _ = dead_code.check_repo(repo)
    assert any("deadHelper" in p for p in problems)
    assert not any("liveHelper" in p for p in problems)
    assert not any("String" in p for p in problems)
    assert not any("init" in p for p in problems)


def test_webui_unreferenced_file_and_dead_export(repo):
    write(repo, "app/web/index.html", '<link href="used.css"><script src="js/app.js"></script>\n')
    write(repo, "app/web/used.css", "body { color: #000; }\n")
    write(repo, "app/web/orphan.css", "body { color: #111; }\n")
    write(
        repo,
        "app/web/js/app.js",
        "export function deadExport() { return 1; }\n"
        "export function usedInternally() { return 2; }\n"
        "usedInternally();\n",
    )
    commit_all(repo)

    problems, _ = dead_code.check_repo(repo)
    assert any("orphan.css" in p for p in problems)
    assert any("deadExport" in p for p in problems)
    assert not any("used.css" in p for p in problems)
    assert not any("usedInternally" in p for p in problems)


def test_unreachable_statements_detected_without_false_positives():
    bad_cpp = "int f(int x) {\n    return x;\n    int y = x + 1;\n}\n"
    assert len(dead_code.check_unreachable_statements("a.cpp", bad_cpp, "cpp")) == 1

    good_cpp = (
        "int f(int x) {\n"
        "    if (x < 0) return 0;\n"
        "    if (x == 1)\n"
        "        return 1;\n"
        "    switch (x) {\n"
        "    case 2:\n"
        "        break;\n"
        "    default:\n"
        "        return 2;\n"
        "    }\n"
        "    return x;\n"
        "}\n"
    )
    assert dead_code.check_unreachable_statements("a.cpp", good_cpp, "cpp") == []

    bad_go = "func f(x int) int {\n\treturn x\n\tx++\n}\n"
    assert len(dead_code.check_unreachable_statements("a.go", bad_go, "go")) == 1

    bad_js = "function f(x) {\n  throw new Error('x');\n  return x;\n}\n"
    assert len(dead_code.check_unreachable_statements("a.js", bad_js, "js")) == 1


def test_main_passes_on_clean_repo(repo):
    write(repo, "engine/core/a.h", "#pragma once\n")
    write(repo, "engine/core/a.cpp", '#include "core/a.h"\nint main() { return 0; }\n')
    commit_all(repo)

    assert dead_code.main([]) == 0
