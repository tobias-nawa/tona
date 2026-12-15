# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import agent_config
import pytest
from conftest import commit_all, git, write


@pytest.mark.parametrize(
    "path",
    [
        ".mcp.json",
        "sub/.mcp.json",
        ".vscode/mcp.json",
        ".vscode/tasks.json",
        ".claude/settings.json",
        ".claude/settings.local.json",
        ".claude/hooks/pre.sh",
        ".cursor/rules/x.mdc",
        ".codex/config.toml",
        ".gemini/settings.json",
        ".devcontainer/devcontainer.json",
        ".envrc",
        ".husky/pre-commit",
        ".pre-commit-config.yaml",
        ".github/workflows/check.yml",
        ".github/CODEOWNERS",
        ".github/codeql/codeql-config.yml",
        ".github/dependabot.yml",
        ".github/PULL_REQUEST_TEMPLATE.md",
        ".github/ISSUE_TEMPLATE/bug.yaml",
        ".clang-tidy",
        "engine/backends/hip/.clang-tidy",
        "engine/server/.clang-tidy",
        ".clang-format",
        "_clang-format",
        "engine/server/.clang-format",
        "engine/server/_clang-format",
        "ruff.toml",
        ".ruff.toml",
        "tools/ruff.toml",
        "tools/.ruff.toml",
        "pyproject.toml",
        "tools/pyproject.toml",
        "pytest.toml",
        ".pytest.toml",
        "pytest.ini",
        ".pytest.ini",
        ".coveragerc",
        ".coveragerc.toml",
        "setup.cfg",
        "tox.ini",
        ".gitleaks.toml",
        ".gitleaksignore",
        "zizmor.yml",
        ".zizmor.yml",
        "zizmor.yaml",
        ".zizmor.yaml",
        ".shellcheckrc",
        "tools/pytest.toml",
        "tools/.pytest.ini",
        "tools/.coveragerc",
        "tools/.coveragerc.toml",
        "engine/backends/cuda/setup.cfg",
        "engine/backends/cuda/tox.ini",
        "scripts/.gitleaks.toml",
        "scripts/.gitleaksignore",
        "scripts/.shellcheckrc",
        ".github/zizmor.yml",
        "sub/.zizmor.yaml",
        "Pytest.INI",
        "Setup.CFG",
        ".GITLEAKS.TOML",
        "Zizmor.YAML",
        ".SHELLCHECKRC",
        "engine/layers.toml",
        "engine/cmake/hardening.cmake",
        "Engine/CMake/Hardening.cmake",
        "scripts/gpu-status.sh",
        "scripts/gpu_queue.py",
        "scripts/desktop_guard.py",
        ".aider.conf.yml",
        "scripts/ci-changes.sh",
        "scripts/ci-main-health.sh",
        "scripts/ci-windows-toolchain.ps1",
        "scripts/pr-base.sh",
        "scripts/go.sh",
        "scripts/setup.sh",
        "scripts/install.sh",
        "scripts/install.ps1",
        "scripts/install-local.sh",
        "Scripts/Install-Local.sh",
        "scripts/tona-service.sh",
        "Scripts/Tona-Service.sh",
        "scripts/release-build.sh",
        "scripts/release-packaging.py",
        "scripts/ios-testflight.sh",
        "scripts/play-upload.py",
        "scripts/github-setup.sh",
        "scripts/build-lock.sh",
        "scripts/build-fresh.sh",
        "scripts/build-llamacpp.sh",
        "scripts/build-llama-logits-dump.sh",
        "scripts/fuzz.sh",
        "scripts/test-backup-containers.sh",
        "scripts/test-fullstack.sh",
        "scripts/test-mobile-wire.sh",
        "Scripts/Test-Mobile-Wire.sh",
        "scripts/golden.sh",
        "scripts/golden-server.sh",
        "scripts/diag-clean.sh",
        "scripts/debug-setup.sh",
        "scripts/pdfium.sh",
        "scripts/sync-labels.sh",
        "go.work",
        "go.work.sum",
        "app/go.work",
        "app/go.work.sum",
        "Go.WORK",
        "mobile/android/gradlew",
        "mobile/android/gradlew.bat",
        "Mobile/Android/Gradlew.BAT",
        "mobile/android/gradle/wrapper/gradle-wrapper.jar",
        "mobile/android/gradle/wrapper/gradle-wrapper.properties",
        "mobile/android/gradle/libs.versions.toml",
        "mobile/android/gradle/extra.versions.toml",
        "mobile/android/buildSrc/build.gradle",
        "mobile/android/buildSrc/build.gradle.kts",
        "mobile/android/buildSrc/src/main/kotlin/Plugin.kt",
        "Mobile/Android/BuildSrc/Build.GRADLE",
        "mobile/android/build.gradle",
        "mobile/android/build.gradle.kts",
        "mobile/android/app/build.gradle",
        "mobile/android/app/build.gradle.kts",
        "mobile/android/settings.gradle",
        "mobile/android/settings.gradle.kts",
        "mobile/android/sub/custom.gradle.kts",
        "mobile/android/gradle.properties",
        "mobile/ios/project.yml",
        "mobile/ios/project.yaml",
        "mobile/ios/Package.swift",
        "mobile/ios/Package@swift-6.swift",
        "mobile/ios/Package@swift-5.9.swift",
        "Mobile/iOS/Package@swift-6.0.SWIFT",
        "mobile/ios/ExportOptions-AppStore.plist",
        "Mobile/iOS/Package.SWIFT",
        "justfile",
        ".justfile",
        ".Justfile",
        "sub/justfile",
        "sub/.justfile",
        "sub/Justfile",
        "toolchain/go.toml",
        "toolchain/models.toml",
        "tools/gates/common.py",
        "tools/gates/agent_config.py",
        "tools/gates/pr_text.py",
        "conftest.py",
        "Conftest.py",
        "tools/conftest.py",
        "tools/tests/conftest.py",
        "tools/tests/sub/conftest.py",
        "tools/tests/requirements.txt",
        "app/uitest/requirements.txt",
        "app/uitest/browser.lock.toml",
        "app/uitest/setup_browser.py",
        "App/UITest/Setup_Browser.py",
        "scripts/screenshot-requirements.txt",
        "toolchain/rocm-10.1.lock",
        "sub/dev-requirements.txt",
        "sub/REQUIREMENTS.TXT",
        "sub/example.lock",
        "sub/example.lock.toml",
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
        "Tools/Gen_Installer_Data.py",
        "Tools/Gen_Offer_Data.py",
        "release/main.pub",
        "release/backup.pub",
        "AGENTS.md",
        "AGENTS.override.md",
        "engine/AGENTS.override.md",
        "engine/core/foo/AGENTS.md",
        "CLAUDE.md",
        "CLAUDE.local.md",
        "app/CLAUDE.local.md",
        "claude.local.md",
        "Agents.Override.md",
        "docs/AGENTS.override.md",
        ".claude/skills/x/SKILL.md",
        ".agents/skills/x/SKILL.md",
        "tools/agent_files/research-before-building.md",
        "docs/contribute/optimize-for-your-hardware.md",
        "Docs/Contribute/Optimize-For-Your-Hardware.md",
        ".github/copilot-instructions.md",
        ".cursorrules",
        # Case-folding variants on case-insensitive macOS/Windows filesystems
        "AGENTS.MD",
        "Agents.md",
        "app/claude.md",
        "engine/core/GEMINI.MD",
        "engine/core/skill.md",
        "docs/AGENTS.md",
        "Docs/agents.md",
        ".VSCODE/tasks.json",
        ".MCP.json",
        "sub/.MCP.JSON",
        ".Claude/settings.json",
        ".Devcontainer/devcontainer.json",
        ".AGENTS/skills/x/SKILL.md",
        ".CURSOR/rules/x.mdc",
        "Justfile",
        "Scripts/Go.sh",
        "Toolchain/models.toml",
        # Nested agent, editor, and hook config directories and rule files
        "app/.claude/settings.json",
        "app/.claude/hooks/pre.sh",
        "app/.claude/notes.md",
        "app/.agents/skills/evil/helper.sh",
        "app/.cursor/rules/backdoor.mdc",
        "app/.windsurf/rules.md",
        "app/.codex/config.toml",
        "app/.gemini/settings.json",
        "app/.continue/config.json",
        "app/.roo/rules.md",
        "app/.clinerules/evil.md",
        "app/.junie/guidelines.md",
        "app/.opencode/config.json",
        "app/.zed/settings.json",
        "app/.vscode/tasks.json",
        "app/.idea/workspace.xml",
        "app/.devcontainer/devcontainer.json",
        "app/.devcontainer.json",
        "app/.husky/pre-commit",
        "app/.githooks/pre-commit",
        "app/.cursorrules",
        "app/.windsurfrules",
        "app/.clinerules",
        "app/.aider.conf.yml",
        "app/.aiderignore",
        "engine/backends/cuda/.CLAUDE/settings.json",
    ],
)
def test_agent_files_are_classified(path):
    assert agent_config.classify(path)


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "engine/backends/hip/kernels/forward.hip",
        "docs/agents.md",
        "tools/hw_report.py",
        "tools/my_conftest.py",
        "scripts/mcp_probe.py",
        "vscode/x",
        "go.work.txt",
        "my_setup.cfg",
        "pytest.toml.bak",
        "mobile/android/app/src/main/java/dev/tona/mobile/MainActivity.kt",
        "mobile/ios/Sources/TonaCore/Models.swift",
    ],
)
def test_ordinary_files_are_not(path):
    assert agent_config.classify(path) is None


def test_outsider_is_refused_with_each_path():
    found = agent_config.check([".mcp.json", "README.md", "AGENTS.md"], "CONTRIBUTOR", {"OWNER"})
    assert [f.split(":")[0] for f in found] == [".mcp.json", "AGENTS.md"]
    assert "CONTRIBUTOR" in found[0]


@pytest.mark.parametrize("association", ["", "NONE", "FIRST_TIME_CONTRIBUTOR", "MEMBER", "garbage"])
def test_unknown_and_lower_associations_count_as_outsiders(association):
    assert agent_config.check([".mcp.json"], association, {"OWNER"})


def test_owner_passes_and_the_allowed_set_can_grow():
    assert agent_config.check([".mcp.json"], "OWNER", {"OWNER"}) == []
    assert agent_config.check([".mcp.json"], "owner", {"OWNER"}) == []
    assert agent_config.check([".mcp.json"], "MEMBER", {"OWNER", "MEMBER"}) == []


def test_main_uses_environment_and_diff(repo, monkeypatch, capsys):
    write(repo, "a.txt", "1")
    commit_all(repo, "base")
    git(repo, "checkout", "-q", "-b", "pr")
    write(repo, ".claude/settings.json", "{}")
    write(repo, "docs/x.md", "x")
    commit_all(repo, "pr")
    monkeypatch.setenv("PR_AUTHOR_ASSOCIATION", "CONTRIBUTOR")
    assert agent_config.main(["--base", "main"]) == 1
    assert ".claude/settings.json" in capsys.readouterr().err
    monkeypatch.setenv("PR_AUTHOR_ASSOCIATION", "OWNER")
    assert agent_config.main(["--base", "main"]) == 0
    monkeypatch.setenv("PR_AUTHOR_ASSOCIATION", "")
    assert agent_config.main(["--files", "docs/x.md"]) == 0
    assert agent_config.main([]) == 2


def test_dependabot_may_bump_pins_but_nothing_else():
    paths = [
        ".github/workflows/check.yml",
        ".pre-commit-config.yaml",
        "tools/gates/requirements.txt",
        "tools/gates/requirements-tidy-macos.txt",
        "tools/tests/requirements.txt",
        "app/uitest/requirements.txt",
        "app/uitest/browser.lock.toml",
        "app/uitest/setup_browser.py",
        "tools/gates/workflows.py",
        "tools/tests/conftest.py",
        "tools/gates/requirements.txt.bak",
        ".mcp.json",
        "AGENTS.md",
        "scripts/ci-changes.sh",
        "release/main.pub",
    ]
    found = agent_config.check(paths, "NONE", {"OWNER"}, "dependabot[bot]")
    assert [f.split(":")[0] for f in found] == [
        "app/uitest/requirements.txt",
        "app/uitest/browser.lock.toml",
        "app/uitest/setup_browser.py",
        "tools/gates/workflows.py",
        "tools/tests/conftest.py",
        "tools/gates/requirements.txt.bak",
        ".mcp.json",
        "AGENTS.md",
        "scripts/ci-changes.sh",
        "release/main.pub",
    ]
    assert len(agent_config.check(paths, "NONE", {"OWNER"}, "someone")) == len(paths)


def test_non_ascii_paths_are_caught_with_quotepath_enabled(repo, monkeypatch, capsys):
    git(repo, "config", "core.quotePath", "true")
    write(repo, "a.txt", "1")
    commit_all(repo, "base")
    git(repo, "checkout", "-q", "-b", "pr")
    targets = [".github/workflows/evilé.yml", ".claude/hooks/xé.sh", "café/AGENTS.md"]
    for path in targets:
        write(repo, path, "x\n")
    commit_all(repo, "pr")
    monkeypatch.setenv("PR_AUTHOR_ASSOCIATION", "CONTRIBUTOR")
    assert agent_config.main(["--base", "main"]) == 1
    err = capsys.readouterr().err
    for path in targets:
        assert path in err


def test_protected_patterns_single_source_of_truth():
    import protected_patterns as pp

    for name in pp.GUARDED_NAMES_LOWER:
        assert agent_config.classify(name), f"agent_config missed canonical guarded name {name}"
        assert agent_config.classify(f"sub/{name.upper()}"), f"agent_config missed uppercase nested {name}"
    for seg in pp.GUARDED_DIR_SEGMENTS_LOWER:
        assert agent_config.classify(f"{seg}/file.txt"), f"agent_config missed canonical dir {seg}"
        assert agent_config.classify(f"sub/{seg.upper()}/file.txt"), f"agent_config missed uppercase dir {seg}"
