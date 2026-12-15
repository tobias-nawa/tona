# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Canonical protected file and directory patterns shared by agent_config, codeowners, and hidden_chars.

This module is the single source of truth for the instruction files, agent/editor/hook directories, and
tool/linter/security configuration files that stay under maintainer control and hidden-character inspection.
`codeowners.py` also derives representative sample paths from these sets to verify `.pre-commit-config.yaml`
stays in sync.
"""

import re
from collections.abc import Iterable
from pathlib import PurePosixPath

# Regular documentation about agents, not an instruction channel.
EXEMPT_EXACT_PATHS = frozenset({"docs/agents.md"})

INSTRUCTION_FILENAMES = (
    "AGENTS.md",
    "AGENTS.override.md",
    "CLAUDE.md",
    "CLAUDE.local.md",
    "GEMINI.md",
    "SKILL.md",
)
INSTRUCTION_FILENAMES_LOWER = frozenset(name.lower() for name in INSTRUCTION_FILENAMES)

AGENT_RULE_FILENAMES_LOWER = frozenset(
    {
        ".cursorrules",
        ".windsurfrules",
        ".clinerules",
    }
)

# Prefix for Aider config/ignore files (.aider.conf.yml, .aiderignore, etc.).
AIDER_PREFIX = ".aider"

EXECUTION_CONFIG_FILENAMES_LOWER = frozenset(
    {
        "justfile",
        ".justfile",
        ".mcp.json",
        "mcp.json",
        ".envrc",
        ".devcontainer.json",
        "go.work",
        "go.work.sum",
        "conftest.py",
    }
)

LINTER_CONFIG_FILENAMES_LOWER = frozenset(
    {
        ".clang-tidy",
        ".clang-format",
        "_clang-format",
        "ruff.toml",
        ".ruff.toml",
        "pyproject.toml",
    }
)

TEST_SECURITY_CONFIG_FILENAMES_LOWER = frozenset(
    {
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
    }
)

TOOL_CONFIG_FILENAMES_LOWER = LINTER_CONFIG_FILENAMES_LOWER | TEST_SECURITY_CONFIG_FILENAMES_LOWER

GUARDED_NAMES_LOWER = (
    INSTRUCTION_FILENAMES_LOWER
    | AGENT_RULE_FILENAMES_LOWER
    | EXECUTION_CONFIG_FILENAMES_LOWER
    | TOOL_CONFIG_FILENAMES_LOWER
)

HIDDEN_CHARS_NAMES_LOWER = INSTRUCTION_FILENAMES_LOWER | AGENT_RULE_FILENAMES_LOWER

AGENT_DIR_SEGMENTS_LOWER = frozenset(
    {
        ".claude",
        ".agents",
        ".cursor",
        ".windsurf",
        ".codex",
        ".gemini",
        ".continue",
        ".roo",
        ".clinerules",
        ".junie",
        ".opencode",
        ".zed",
    }
)

EDITOR_HOOK_DIR_SEGMENTS_LOWER = frozenset(
    {
        ".vscode",
        ".idea",
        ".devcontainer",
        ".husky",
        ".githooks",
    }
)

GUARDED_DIR_SEGMENTS_LOWER = AGENT_DIR_SEGMENTS_LOWER | EDITOR_HOOK_DIR_SEGMENTS_LOWER

GUARDED_ROOT_PREFIXES = (
    ".github/",
    "tools/gates/",
    "tools/agent_files/",
    "toolchain/",
    "mobile/android/gradle/",
    "mobile/android/buildSrc/",
)

DEPENDENCY_LOCKFILE_EXACT_PATHS_LOWER = frozenset({"app/uitest/setup_browser.py"})

PROTECTED_CI_INSTALL_SERVICE_SCRIPTS = (
    "scripts/build-fresh.sh",
    "scripts/build-llama-logits-dump.sh",
    "scripts/build-llamacpp.sh",
    "scripts/debug-setup.sh",
    "scripts/diag-clean.sh",
    "scripts/fuzz.sh",
    "scripts/golden-server.sh",
    "scripts/golden.sh",
    "scripts/install-local.sh",
    "scripts/test-backup-containers.sh",
    "scripts/test-fullstack.sh",
    "scripts/test-mobile-wire.sh",
    "scripts/tona-service.sh",
)

HIDDEN_CHARS_ROOT_PREFIXES = (
    ".github/skills/",
    "tools/agent_files/",
    "data/modeldb/",
)

HIDDEN_CHARS_TEMPLATE_PREFIXES = (
    ".github/PULL_REQUEST_TEMPLATE",
    ".github/ISSUE_TEMPLATE/",
)

HIDDEN_CHARS_EXACT_FILES = (
    "docs/contribute/optimize-for-your-hardware.md",
    ".github/copilot-instructions.md",
)

HIDDEN_CHARS_PROMPT_DIRS = ("bench/", "scripts/")


def exact_names_regex(names: Iterable[str]) -> str:
    """Build a case-insensitive-ready regex matching any basename in `names` at root or nested depth."""
    alts = "|".join(re.escape(name) for name in sorted(names))
    return rf"(^|/)(?:{alts})$"


def dir_segments_regex(segments: Iterable[str]) -> str:
    """Build a case-insensitive-ready regex matching any path inside a directory segment in `segments`."""
    alts = "|".join(re.escape(seg) for seg in sorted(segments))
    return rf"(^|/)(?:{alts})/"


def is_dependency_lockfile(path: str) -> bool:
    """Whether `path` is a dependency manifest, lockfile, toolchain pin, or browser installer."""
    normalized = PurePosixPath(path).as_posix().lower()
    if normalized in DEPENDENCY_LOCKFILE_EXACT_PATHS_LOWER:
        return True
    name = PurePosixPath(normalized).name
    if "requirements" in name and name.endswith(".txt"):
        return True
    if name.endswith((".lock", ".lock.toml")):
        return True
    return normalized.startswith("toolchain/") and name.endswith(".toml")


def codeowners_sample_paths() -> list[str]:
    """Representative paths every layer protecting CODEOWNERS paths must match."""
    paths = [
        ".pre-commit-config.yaml",
        "app/uitest/setup_browser.py",
        "app/uitest/requirements.txt",
        "sub/dev-requirements.txt",
        "sub/REQUIREMENTS.TXT",
        "toolchain/rocm-10.1.lock",
        "sub/example.lock",
        "app/uitest/browser.lock.toml",
        "sub/example.lock.toml",
        "toolchain/models.toml",
        "CMakeLists.txt",
        "engine/CMakeLists.txt",
        "installer/CMakeLists.txt",
        "engine/gguf/module.cmake",
        "sub/CMAKELISTS.TXT",
        "sub/EXAMPLE.CMAKE",
    ]
    for name in sorted(GUARDED_NAMES_LOWER):
        paths.extend([name, f"sub/{name}", f"sub/{name.upper()}"])
    paths.extend([f"{AIDER_PREFIX}.conf.yml", f"sub/{AIDER_PREFIX}ignore", f"sub/{AIDER_PREFIX.upper()}.CONF.YML"])
    for seg in sorted(GUARDED_DIR_SEGMENTS_LOWER):
        paths.extend([f"{seg}/x.txt", f"sub/{seg}/x.txt", f"sub/{seg.upper()}/x.txt"])
    for prefix in GUARDED_ROOT_PREFIXES:
        paths.append(f"{prefix}x.txt")
    return paths


def hidden_chars_sample_paths() -> list[str]:
    """Representative paths the hidden-chars pre-commit hook must match."""
    paths: list[str] = list(HIDDEN_CHARS_EXACT_FILES)
    for name in sorted(HIDDEN_CHARS_NAMES_LOWER):
        paths.extend([name, f"sub/{name}", f"sub/{name.upper()}"])
    for seg in sorted(AGENT_DIR_SEGMENTS_LOWER):
        paths.extend([f"{seg}/x.md", f"sub/{seg}/x.md", f"sub/{seg.upper()}/x.md"])
    for prefix in HIDDEN_CHARS_ROOT_PREFIXES + HIDDEN_CHARS_TEMPLATE_PREFIXES + HIDDEN_CHARS_PROMPT_DIRS:
        paths.append(f"{prefix}x.md" if prefix.endswith("/") else f"{prefix}.md")
    return paths
