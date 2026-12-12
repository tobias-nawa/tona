# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
from pathlib import Path

import codeowners
import pytest
from conftest import commit_all, write

REAL = (Path(__file__).resolve().parents[2] / ".github/CODEOWNERS").read_text(encoding="utf-8")
M = codeowners.MAINTAINER


def owners(text: str, path: str) -> list[str]:
    rules, problems = codeowners.parse(text)
    assert problems == []
    return codeowners.owners_of(path, rules)


@pytest.mark.parametrize(
    ("pattern", "path", "hit"),
    [
        ("AGENTS.md", "AGENTS.md", True),
        ("AGENTS.md", "engine/core/x/AGENTS.md", True),
        ("/AGENTS.md", "engine/core/x/AGENTS.md", False),
        ("/tools/gates/", "tools/gates/common.py", True),
        ("/tools/gates/", "tools/gates_other/x.py", False),
        ("/scripts/release*", "scripts/release-build.sh", True),
        ("/scripts/release*", "scripts/sub/release-x.sh", False),
        ("/engine/core/*.h", "engine/core/backend.h", True),
        ("/engine/core/*.h", "engine/backends/metal/x.h", False),
        ("docs/**/x.md", "docs/a/b/x.md", True),
        ("/tools/tests/test_gates_*.py", "tools/tests/test_gates_a.py", True),
    ],
)
def test_pattern_matching(pattern, path, hit):
    assert bool(codeowners.pattern_regex(pattern).match(path)) is hit


def test_the_last_match_wins():
    text = f"/engine/backends/foo/ @owner\n/engine/backends/foo/AGENTS.md {M}\n"
    assert owners(text, "engine/backends/foo/x.cpp") == ["@owner"]
    assert owners(text, "engine/backends/foo/AGENTS.md") == [M]


def test_the_real_file_keeps_the_protected_paths_with_the_maintainer():
    paths = [
        "engine/backends/metal/AGENTS.md",
        "engine/backends/metal/CLAUDE.md",
        "engine/backends/hip/kernels/forward.hip",
    ]
    assert codeowners.check(REAL, paths) == []


@pytest.mark.parametrize(
    "path",
    [
        "GEMINI.md",
        "scripts/ci-changes.sh",
        "scripts/ci-main-health.sh",
        "scripts/ci-windows-toolchain.ps1",
        "scripts/pr-base.sh",
        "scripts/pdfium.sh",
        "scripts/sync-labels.sh",
        "scripts/ios-testflight.sh",
        "scripts/play-upload.py",
        "scripts/github-setup.sh",
        "scripts/build-lock.sh",
        "mobile/android/gradlew",
        "mobile/android/gradle/wrapper/gradle-wrapper.jar",
        "mobile/android/gradle/wrapper/gradle-wrapper.properties",
        "tools/pr_bot.py",
        "tools/issue_bot.py",
        "tools/author_verified.py",
        "tools/select_rules.py",
        "tools/select_checks.py",
        "tools/select_cmake.py",
        "tools/select_graph.py",
        "tools/hw_status_report.py",
        "tools/check_hardening.py",
        "tools/gen_app_icons.py",
        "tools/tests/conftest.py",
        "tools/tests/requirements.txt",
        "release/main.pub",
        "release/backup.pub",
    ],
)
def test_ci_and_privileged_scripts_are_maintainer_owned(path):
    assert owners(REAL, path) == [M]
    assert path in codeowners.PROTECTED


@pytest.mark.parametrize(
    "path",
    [
        "engine/backends/foo/GEMINI.md",
        "tools/tests/test_sqlite_open.py",
        "tools/tests/test_list_iter_move_only.py",
        "tools/tests/test_modeldb_sync.py",
        "tools/tests/test_mobile_i18n.py",
    ],
)
def test_gemini_and_all_gate_tests_are_maintainer_owned(path):
    assert owners(REAL, path) == [M]


def test_a_backend_owner_without_a_line_for_agents_md_is_caught():
    text = REAL + "/engine/backends/foo/ @someone\n"
    problems = codeowners.check(text, ["engine/backends/foo/AGENTS.md", "engine/backends/foo/x.cpp"])
    assert len(problems) == 1
    assert "engine/backends/foo/AGENTS.md: owned by @someone" in problems[0]
    fixed = text + f"/engine/backends/foo/AGENTS.md {M}\n"
    assert codeowners.check(fixed, ["engine/backends/foo/AGENTS.md"]) == []


def test_an_extra_owner_or_a_missing_rule_is_caught():
    shared = REAL.replace(f"/tools/gates/                              {M}", f"/tools/gates/ {M} @other")
    assert any("tools/gates/common.py" in p for p in codeowners.check(shared, []))
    assert any("nobody" in p for p in codeowners.check("# empty\n", []))


def test_a_line_without_an_owner_is_a_problem():
    _, problems = codeowners.parse("/tools/gates/\n")
    assert len(problems) == 1 and "no owner" in problems[0]


def test_main_needs_the_file(repo, capsys):
    write(repo, "README.md", "x")
    commit_all(repo)
    assert codeowners.main() == 1
    write(repo, ".github/CODEOWNERS", REAL)
    commit_all(repo)
    assert codeowners.main() == 0
