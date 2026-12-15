# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
from pathlib import Path

import agent_config
import codeowners
import protected_patterns
import pytest
from conftest import commit_all, git, write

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
        "AGENTS.override.md",
        "engine/AGENTS.override.md",
        "engine/backends/cuda/AGENTS.override.md",
        "CLAUDE.local.md",
        "app/CLAUDE.local.md",
        "engine/backends/cuda/CLAUDE.local.md",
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
        "mobile/android/gradlew.bat",
        "mobile/android/gradle/wrapper/gradle-wrapper.jar",
        "mobile/android/gradle/wrapper/gradle-wrapper.properties",
        "mobile/android/gradle/libs.versions.toml",
        "mobile/android/gradle/extra.versions.toml",
        "mobile/android/buildSrc/build.gradle",
        "mobile/android/buildSrc/build.gradle.kts",
        "mobile/android/build.gradle",
        "mobile/android/build.gradle.kts",
        "mobile/android/app/build.gradle",
        "mobile/android/app/build.gradle.kts",
        "mobile/android/settings.gradle",
        "mobile/android/settings.gradle.kts",
        "mobile/android/gradle.properties",
        "mobile/ios/project.yml",
        "mobile/ios/project.yaml",
        "mobile/ios/Package.swift",
        "mobile/ios/Package@swift-6.swift",
        "mobile/ios/ExportOptions-AppStore.plist",
        "go.work",
        "go.work.sum",
        "app/go.work",
        "app/go.work.sum",
        "conftest.py",
        "tools/conftest.py",
        "tools/tests/sub/conftest.py",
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
        "tools/gen_installer_data.py",
        "tools/gen_offer_data.py",
        "tools/tests/conftest.py",
        "tools/tests/requirements.txt",
        "release/main.pub",
        "release/backup.pub",
        ".clang-tidy",
        "engine/backends/hip/.clang-tidy",
        "engine/server/.clang-tidy",
        ".clang-format",
        "_clang-format",
        "engine/server/.clang-format",
        "engine/server/_clang-format",
        "ruff.toml",
        ".ruff.toml",
        "pyproject.toml",
        "tools/ruff.toml",
        "tools/.ruff.toml",
        "tools/pyproject.toml",
        ".aider.conf.yml",
        "engine/layers.toml",
        "engine/cmake/hardening.cmake",
        ".github/codeql/codeql-config.yml",
        "scripts/gpu-status.sh",
        "scripts/desktop_guard.py",
        "scripts/setup.sh",
        "scripts/go.sh",
        "scripts/install.sh",
        "scripts/install.ps1",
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
    assert any("engine/backends/foo/AGENTS.md: owned by @someone" in p for p in problems)
    placed_above = REAL.replace(
        f"/engine/backends/cuda/                     {M}",
        f"/engine/backends/cuda/                     {M}\n/engine/backends/foo/                      @someone",
    )
    assert codeowners.check(placed_above, ["engine/backends/foo/AGENTS.md", "engine/backends/foo/x.cpp"]) == []
    assert owners(placed_above, "engine/backends/foo/x.cpp") == ["@someone"]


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


@pytest.mark.parametrize(
    "path",
    [
        "AGENTS.MD",
        "Agents.md",
        "AGENTS.OVERRIDE.md",
        "engine/Agents.Override.md",
        "app/claude.md",
        "app/claude.local.md",
        "engine/core/GEMINI.MD",
        "engine/core/skill.md",
    ],
)
def test_case_folded_agent_instruction_files_are_caught(path):
    assert codeowners.guarded([path]) == [path]
    # Unowned paths (or paths under a non-maintainer folder) fail because CODEOWNERS rules are case-sensitive.
    rules = REAL.replace(f"/engine/core/                              {M}", "/engine/core/ @someone")
    problems = codeowners.check(rules, [path])
    assert any(path in p for p in problems)


def test_docs_agents_md_remains_allowed():
    assert codeowners.check(REAL, ["docs/agents.md"]) == []


def test_nested_linter_configs_stay_maintainer_owned_over_backend_owners():
    text = REAL.replace(f"/engine/backends/cuda/                     {M}", "/engine/backends/cuda/ @someone")
    for name in (
        ".clang-tidy",
        ".clang-format",
        "_clang-format",
        "ruff.toml",
        ".ruff.toml",
        "pyproject.toml",
        "go.work",
        "go.work.sum",
        "conftest.py",
    ):
        path = f"engine/backends/cuda/{name}"
        assert owners(text, path) == [M]
        assert codeowners.guarded([path]) == [path]
    # A non-maintainer folder rule appended after the unanchored linter rules is caught by codeowners.check.
    overridden = REAL + "/engine/backends/foo/ @someone\n"
    problems = codeowners.check(overridden, ["engine/backends/foo/.clang-tidy"])
    assert any("engine/backends/foo/.clang-tidy: owned by @someone" in p for p in problems)


def test_non_ascii_paths_are_caught_with_quotepath_enabled(repo, capsys):
    git(repo, "config", "core.quotePath", "true")
    write(repo, ".github/CODEOWNERS", REAL + "/café/ @someone\n/.claude/hooks/ @someone\n")
    targets = [".github/workflows/evilé.yml", ".claude/hooks/xé.sh", "café/AGENTS.md"]
    for path in targets:
        write(repo, path, "x\n")
    commit_all(repo)
    tracked = codeowners.tracked(str(repo))
    for path in targets:
        assert path in tracked
    assert codeowners.main() == 1
    err = capsys.readouterr().err
    assert ".claude/hooks/xé.sh" in err
    assert "café/AGENTS.md" in err


TOOL_CONFIG_NAMES = tuple(sorted(protected_patterns.TEST_SECURITY_CONFIG_FILENAMES_LOWER))

AGENT_CONFIG_SAMPLES = [
    ".mcp.json",
    "mcp.json",
    "engine/backends/cuda/.mcp.json",
    "engine/backends/cuda/mcp.json",
    ".claude/settings.json",
    ".claude/hooks/pre.sh",
    ".cursor/rules/x.mdc",
    ".windsurf/rules.md",
    ".codex/config.toml",
    ".gemini/settings.json",
    ".continue/config.json",
    ".roo/rules.md",
    ".clinerules/x.md",
    ".junie/guidelines.md",
    ".opencode/config.json",
    ".zed/settings.json",
    ".vscode/tasks.json",
    ".idea/workspace.xml",
    ".devcontainer/devcontainer.json",
    ".devcontainer.json",
    ".envrc",
    "engine/backends/cuda/.envrc",
    ".husky/pre-commit",
    ".githooks/pre-commit",
    ".pre-commit-config.yaml",
    "justfile",
    ".justfile",
    "Justfile",
    ".Justfile",
    "engine/backends/cuda/justfile",
    "engine/backends/cuda/.justfile",
    ".github/workflows/check.yml",
    "engine/layers.toml",
    "engine/cmake/hardening.cmake",
    ".clang-tidy",
    "scripts/gpu-status.sh",
    "scripts/ci-changes.sh",
    "scripts/ci-windows-toolchain.ps1",
    "scripts/pr-base.sh",
    "scripts/go.sh",
    "scripts/setup.sh",
    "scripts/install.sh",
    "scripts/release-build.sh",
    "scripts/ios-testflight.sh",
    "scripts/github-setup.sh",
    "scripts/build-lock.sh",
    "scripts/pdfium.sh",
    "scripts/sync-labels.sh",
    *protected_patterns.PROTECTED_CI_INSTALL_SERVICE_SCRIPTS,
    "go.work",
    "go.work.sum",
    "engine/backends/cuda/go.work",
    "engine/backends/cuda/go.work.sum",
    "mobile/android/gradlew",
    "mobile/android/gradle/wrapper/gradle-wrapper.properties",
    "mobile/android/gradle/libs.versions.toml",
    "mobile/android/gradle/extra.versions.toml",
    "mobile/android/buildSrc/build.gradle",
    "mobile/android/buildSrc/src/main/kotlin/Plugin.kt",
    "mobile/android/build.gradle",
    "mobile/android/build.gradle.kts",
    "mobile/android/app/build.gradle",
    "mobile/android/app/build.gradle.kts",
    "mobile/android/settings.gradle",
    "mobile/android/settings.gradle.kts",
    "mobile/android/gradle.properties",
    "mobile/ios/project.yml",
    "mobile/ios/project.yaml",
    "mobile/ios/Package.swift",
    "mobile/ios/Package@swift-6.swift",
    "mobile/ios/ExportOptions-AppStore.plist",
    "toolchain/models.toml",
    "tools/gates/common.py",
    "conftest.py",
    "tools/conftest.py",
    "tools/tests/conftest.py",
    "tools/tests/sub/conftest.py",
    "engine/backends/cuda/conftest.py",
    "tools/tests/requirements.txt",
    "app/uitest/requirements.txt",
    "app/uitest/browser.lock.toml",
    "app/uitest/setup_browser.py",
    "scripts/screenshot-requirements.txt",
    "toolchain/rocm-10.1.lock",
    "engine/backends/cuda/requirements.txt",
    "engine/backends/cuda/example.lock",
    "engine/backends/cuda/example.lock.toml",
    "tools/pr_bot.py",
    "tools/select_rules.py",
    "tools/check_hardening.py",
    "tools/gen_installer_data.py",
    "tools/gen_offer_data.py",
    "release/main.pub",
    "AGENTS.md",
    "AGENTS.override.md",
    "engine/AGENTS.override.md",
    "engine/backends/cuda/AGENTS.override.md",
    "CLAUDE.md",
    "CLAUDE.local.md",
    "app/CLAUDE.local.md",
    "engine/backends/cuda/CLAUDE.local.md",
    "GEMINI.md",
    ".agents/skills/x/SKILL.md",
    ".claude/skills/x/SKILL.md",
    "tools/agent_files/x.md",
    "docs/contribute/optimize-for-your-hardware.md",
    ".cursorrules",
    ".windsurfrules",
    ".clinerules",
    ".aider.conf.yml",
    ".aiderignore",
    # Nested agent, editor, and hook configs (including under a delegated backend folder)
    "app/.claude/settings.json",
    "app/.agents/skills/evil/helper.sh",
    "app/.cursor/rules/backdoor.mdc",
    "app/.vscode/tasks.json",
    "app/.devcontainer/devcontainer.json",
    "app/.husky/pre-commit",
    "engine/backends/cuda/.claude/settings.json",
    "engine/backends/cuda/.agents/skills/evil/helper.sh",
    "engine/backends/cuda/.cursor/rules/backdoor.mdc",
    "engine/backends/cuda/.windsurf/rules.md",
    "engine/backends/cuda/.codex/config.toml",
    "engine/backends/cuda/.gemini/settings.json",
    "engine/backends/cuda/.vscode/tasks.json",
    "engine/backends/cuda/.idea/workspace.xml",
    "engine/backends/cuda/.devcontainer/devcontainer.json",
    "engine/backends/cuda/.husky/pre-commit",
    "engine/backends/cuda/.githooks/pre-commit",
    "engine/backends/cuda/.cursorrules",
    "engine/backends/cuda/.windsurfrules",
    "engine/backends/cuda/.clinerules",
    "engine/backends/cuda/.aider.conf.yml",
    *TOOL_CONFIG_NAMES,
    *(f"engine/backends/cuda/{name}" for name in TOOL_CONFIG_NAMES),
]


def test_every_agent_config_rule_is_exclusively_maintainer_owned_in_codeowners():
    for regex, what in agent_config.RULES:
        assert any(regex.search(p) for p in AGENT_CONFIG_SAMPLES), f"no sample covers agent_config rule: {what}"
    overridden = REAL.replace(f"/engine/backends/cuda/                     {M}", "/engine/backends/cuda/ @someone")
    for path in AGENT_CONFIG_SAMPLES:
        assert agent_config.classify(path), f"{path} not classified by agent_config"
        assert owners(REAL, path) == [M], f"{path} not exclusively owned by {M}"
        assert owners(overridden, path) == [M], f"{path} lost maintainer ownership under backend owner"


@pytest.mark.parametrize(
    "path",
    [
        "app/.claude/settings.json",
        "app/.agents/skills/evil/helper.sh",
        "app/.cursor/rules/backdoor.mdc",
        "app/.vscode/tasks.json",
        "app/.devcontainer/devcontainer.json",
        "app/.husky/pre-commit",
        "app/.CLAUDE/settings.json",
        "app/.aider.conf.yml",
        "app/CLAUDE.local.md",
        "app/AGENTS.override.md",
    ],
)
def test_nested_agent_editor_and_hook_dirs_are_guarded_and_caught(path):
    assert codeowners.guarded([path]) == [path]
    overridden = REAL + "/app/ @someone\n"
    problems = codeowners.check(overridden, [path])
    assert any(f"{path}: owned by @someone" in p for p in problems)


def test_root_prefixes_are_not_matched_when_nested():
    for path in (
        "app/tools/gates/example.py",
        "app/tools/agent_files/example.md",
        "app/.github/workflows/example.yml",
        "app/mobile/android/gradle/example.toml",
        "app/mobile/android/buildSrc/example.kt",
    ):
        assert codeowners.guarded([path]) == []


def test_pre_commit_hooks_cover_local_and_override_instruction_files():
    import re

    cfg = (Path(__file__).resolve().parents[2] / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    for hook_id in ("hidden-chars", "codeowners"):
        m = re.search(rf"- id: {hook_id}\n(?:[^\n]*\n)*?\s+files:\s*(.+)", cfg)
        assert m, f"missing files regex for {hook_id}"
        pattern = re.compile(m.group(1).strip())
        for path in ("CLAUDE.local.md", "app/CLAUDE.local.md", "AGENTS.override.md", "engine/AGENTS.override.md"):
            assert pattern.search(path), f"{hook_id} files regex missed {path}"


def test_higher_precedence_tool_configs_are_protected_across_all_layers():
    import re

    cfg = (Path(__file__).resolve().parents[2] / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    m = re.search(r"- id: codeowners\n(?:[^\n]*\n)*?\s+files:\s*(.+)", cfg)
    assert m
    hook_re = re.compile(m.group(1).strip())
    overridden = REAL.replace(f"/engine/backends/cuda/                     {M}", "/engine/backends/cuda/ @someone")
    for name in TOOL_CONFIG_NAMES:
        for path in (name, f"engine/backends/cuda/{name}"):
            assert path in codeowners.PROTECTED
            assert owners(overridden, path) == [M]
            assert codeowners.guarded([path]) == [path]
            assert hook_re.search(path), f"codeowners hook files regex missed {path}"
        upper = f"tools/{name.upper()}"
        assert codeowners.guarded([upper]) == [upper]
        assert hook_re.search(upper), f"codeowners hook files regex missed {upper}"


def test_pre_commit_sync_passes_on_real_config_and_detects_drift(repo):
    real_cfg = (Path(__file__).resolve().parents[2] / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert codeowners.check_pre_commit_sync(real_cfg) == []

    # Removing a protected directory or config from either hook's files regex is caught immediately.
    drifted_co = real_cfg.replace("|conftest\\.py", "")
    probs = codeowners.check_pre_commit_sync(drifted_co)
    assert any("codeowners" in p and "conftest.py" in p for p in probs)

    drifted_hc = real_cfg.replace("|opencode", "")
    hc_probs = codeowners.check_pre_commit_sync(drifted_hc)
    assert any("hidden-chars" in p and ".opencode/x.md" in p for p in hc_probs)

    # Missing hook or invalid regex is reported cleanly.
    assert any("missing a `files:` regex" in p for p in codeowners.check_pre_commit_sync("repos: []\n"))
    bad_re = "- id: codeowners\n  files: [\n- id: hidden-chars\n  files: [\n"
    assert any("invalid `files:` regex" in p for p in codeowners.check_pre_commit_sync(bad_re))

    # main() enforces pre-commit sync when .pre-commit-config.yaml is present in the repo.
    write(repo, ".github/CODEOWNERS", REAL)
    write(repo, ".pre-commit-config.yaml", drifted_co)
    commit_all(repo)
    assert codeowners.main() == 1
    write(repo, ".pre-commit-config.yaml", real_cfg)
    commit_all(repo)
    assert codeowners.main() == 0
