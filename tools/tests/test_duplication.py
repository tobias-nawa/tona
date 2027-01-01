# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for tools/gates/duplication.py."""

import duplication
from conftest import commit_all, write


def _block(prefix: str, n: int = 26) -> str:
    return "\n".join(f"    acc += compute_step_{i}({prefix}, {i});" for i in range(n))


def test_same_module_duplication_flagged(repo):
    body = _block("val", 26)
    write(repo, "engine/core/a.cpp", f"int f(int val) {{\n    int acc = 0;\n{body}\n    return acc;\n}}\n")
    write(repo, "engine/core/b.cpp", f"int g(int val) {{\n    int acc = 0;\n{body}\n    return acc;\n}}\n")
    commit_all(repo)

    problems, checked = duplication.check_repo(repo)
    assert checked == 2
    assert len(problems) == 1
    assert "engine/core/a.cpp" in problems[0] and "engine/core/b.cpp" in problems[0]


def test_cross_backend_isolation_not_flagged(repo):
    body = _block("val", 30)
    write(repo, "engine/backends/hip/a.hip", f"int f(int val) {{\n    int acc = 0;\n{body}\n    return acc;\n}}\n")
    write(repo, "engine/backends/cuda/a.cu", f"int f(int val) {{\n    int acc = 0;\n{body}\n    return acc;\n}}\n")
    write(repo, "engine/backends/metal/a.mm", f"int f(int val) {{\n    int acc = 0;\n{body}\n    return acc;\n}}\n")
    commit_all(repo)

    problems, _ = duplication.check_repo(repo)
    assert problems == []


def test_tests_and_generated_files_excluded(repo):
    body = _block("val", 30)
    write(repo, "engine/core/tests/t1.cpp", f"void a(int val) {{\n{body}\n}}\n")
    write(repo, "engine/core/tests/t2.cpp", f"void b(int val) {{\n{body}\n}}\n")
    write(repo, "engine/gguf/quant_tables.h", f"// gen\n{body}\n")
    write(repo, "engine/gguf/unicode_tables.h", f"// gen\n{body}\n")
    commit_all(repo)

    problems, _ = duplication.check_repo(repo)
    assert problems == []


def test_short_shared_blocks_under_threshold_pass(repo):
    body = _block("val", 10)
    write(repo, "app/internal/x/a.go", f"package x\nfunc a(val int) int {{\n\tacc := 0\n{body}\n\treturn acc\n}}\n")
    write(repo, "app/internal/x/b.go", f"package x\nfunc b(val int) int {{\n\tacc := 0\n{body}\n\treturn acc\n}}\n")
    commit_all(repo)

    problems, _ = duplication.check_repo(repo)
    assert problems == []


def test_main_returns_nonzero_on_duplicate(repo):
    body = _block("val", 26)
    write(repo, "app/web/js/a.js", f"function a(val) {{\n  let acc = 0;\n{body}\n  return acc;\n}}\n")
    write(repo, "app/web/js/b.js", f"function b(val) {{\n  let acc = 0;\n{body}\n  return acc;\n}}\n")
    commit_all(repo)

    assert duplication.main([]) == 1
