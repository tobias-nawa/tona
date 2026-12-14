# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""CODEOWNERS gate: the paths that decide what agents read and what runs on a machine stay with the maintainer.

Usage: codeowners.py   (reads .github/CODEOWNERS and the tracked files; no arguments)

GitHub applies the last matching line of `.github/CODEOWNERS`. A backend owner who is given a folder
(`/engine/backends/foo/ @someone`) would therefore also own the `AGENTS.md` inside it unless a later line takes it back.
The gate resolves owners the way GitHub does and fails when
- the file is missing or a line has a pattern but no `@owner`;
- one of the PROTECTED paths (instruction files, CI and gates, updater and release scripts, core, the HIP backend with
  the megakernel, the CODEOWNERS file itself) is not owned by the maintainer;
- a tracked `AGENTS.md`, `CLAUDE.md`, `GEMINI.md` or `SKILL.md` anywhere, or a file under `.claude/`, `.agents/`,
  `.github/`, `tools/gates/`, `tools/agent_files/`, `toolchain/` is not owned by the maintainer (a new backend folder
  with an owner line and no AGENTS.md line below it is caught here);
- a tracked dependency lockfile or manifest (`*requirements*.txt`, `*.lock`, `*.lock.toml`, `toolchain/*.toml`, or
  `app/uitest/setup_browser.py`) is not owned by the maintainer or is not classified by `tools/gates/agent_config.py`.

What it cannot check: that GitHub sees the same owner (a typo in the handle that still matches MAINTAINER passes; teams
and e-mail owners are not resolved), and that review is required (that is `REQUIRED_APPROVALS` in the ruleset).
"""

import re
import subprocess
import sys
from pathlib import PurePosixPath

import agent_config
from common import repo_root, report
from protected_patterns import (
    AIDER_PREFIX,
    EXEMPT_EXACT_PATHS,
    GUARDED_DIR_SEGMENTS_LOWER,
    GUARDED_NAMES_LOWER,
    GUARDED_ROOT_PREFIXES,
    codeowners_sample_paths,
    hidden_chars_sample_paths,
    is_dependency_lockfile,
)

MAINTAINER = "@tobias-nawa"
CODEOWNERS = ".github/CODEOWNERS"
PRE_COMMIT_CONFIG = ".pre-commit-config.yaml"
PROTECTED = [
    "AGENTS.md",
    "AGENTS.override.md",
    "engine/AGENTS.override.md",
    "engine/backends/cuda/AGENTS.override.md",
    "CLAUDE.md",
    "CLAUDE.local.md",
    "app/CLAUDE.local.md",
    "engine/backends/cuda/CLAUDE.local.md",
    "GEMINI.md",
    ".claude/skills/x/SKILL.md",
    "app/.claude/settings.json",
    ".agents/skills/x/SKILL.md",
    "app/.agents/skills/evil/helper.sh",
    "tools/agent_files/x.md",
    "docs/contribute/optimize-for-your-hardware.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    ".github/CODEOWNERS",
    ".github/workflows/check.yml",
    ".github/codeql/codeql-config.yml",
    ".github/PULL_REQUEST_TEMPLATE.md",
    "tools/gates/common.py",
    ".pre-commit-config.yaml",
    "justfile",
    ".justfile",
    "Justfile",
    ".Justfile",
    "engine/backends/cuda/justfile",
    "engine/backends/cuda/.justfile",
    ".mcp.json",
    "mcp.json",
    "engine/backends/cuda/.mcp.json",
    "engine/backends/cuda/mcp.json",
    ".envrc",
    "engine/backends/cuda/.envrc",
    ".vscode/tasks.json",
    "app/.vscode/tasks.json",
    ".idea/workspace.xml",
    ".devcontainer/devcontainer.json",
    "app/.devcontainer/devcontainer.json",
    ".devcontainer.json",
    ".husky/pre-commit",
    "app/.husky/pre-commit",
    ".githooks/pre-commit",
    ".cursor/rules/x.mdc",
    "app/.cursor/rules/backdoor.mdc",
    ".windsurf/rules.md",
    ".codex/config.toml",
    ".gemini/settings.json",
    ".continue/config.json",
    ".roo/rules.md",
    ".clinerules/x.md",
    ".junie/guidelines.md",
    ".opencode/config.json",
    ".zed/settings.json",
    ".cursorrules",
    ".windsurfrules",
    ".clinerules",
    ".aiderignore",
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
    "engine/backends/cuda/pytest.toml",
    "engine/backends/cuda/.pytest.toml",
    "engine/backends/cuda/pytest.ini",
    "engine/backends/cuda/.pytest.ini",
    "engine/backends/cuda/.coveragerc",
    "engine/backends/cuda/.coveragerc.toml",
    "engine/backends/cuda/setup.cfg",
    "engine/backends/cuda/tox.ini",
    "engine/backends/cuda/.gitleaks.toml",
    "engine/backends/cuda/.gitleaksignore",
    "engine/backends/cuda/zizmor.yml",
    "engine/backends/cuda/.zizmor.yml",
    "engine/backends/cuda/zizmor.yaml",
    "engine/backends/cuda/.zizmor.yaml",
    "engine/backends/cuda/.shellcheckrc",
    ".aider.conf.yml",
    "engine/layers.toml",
    "engine/cmake/hardening.cmake",
    "engine/update/updater.cpp",
    "installer/CMakeLists.txt",
    "toolchain/models.toml",
    "release/main.pub",
    "release/backup.pub",
    "scripts/release-build.sh",
    "scripts/ios-testflight.sh",
    "scripts/play-upload.py",
    "scripts/github-setup.sh",
    "scripts/build-lock.sh",
    "scripts/ci-changes.sh",
    "scripts/ci-main-health.sh",
    "scripts/ci-windows-toolchain.ps1",
    "scripts/pr-base.sh",
    "scripts/pdfium.sh",
    "scripts/sync-labels.sh",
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
    "tools/tests/conftest.py",
    "tools/tests/requirements.txt",
    "app/uitest/browser.lock.toml",
    "app/uitest/requirements.txt",
    "app/uitest/setup_browser.py",
    "scripts/screenshot-requirements.txt",
    "toolchain/rocm-10.1.lock",
    "engine/backends/cuda/requirements.txt",
    "engine/backends/cuda/example.lock",
    "engine/backends/cuda/example.lock.toml",
    "docs/maintain/release.md",
    "engine/backends/hip/runtime/mega_abort.cpp",
    "engine/core/backend.h",
    "scripts/gpu_queue.py",
    "scripts/gpu-status.sh",
    "scripts/desktop_guard.py",
    "scripts/setup.sh",
    "scripts/go.sh",
    "scripts/install.sh",
    "scripts/install.ps1",
]


def pattern_regex(pattern: str) -> re.Pattern[str]:
    """The gitignore-style pattern of CODEOWNERS as a regular expression on a repo-relative path."""
    anchored = pattern.startswith("/") or "/" in pattern.rstrip("/")
    directory = pattern.endswith("/")
    body = pattern.strip("/")
    out = ""
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif body.startswith("**", i):
            out += ".*"
            i += 2
        elif body[i] == "*":
            out += "[^/]*"
            i += 1
        elif body[i] == "?":
            out += "[^/]"
            i += 1
        else:
            out += re.escape(body[i])
            i += 1
    prefix = "^" if anchored else "^(?:.*/)?"
    suffix = "/.*$" if directory else "(?:/.*)?$"
    return re.compile(prefix + out + suffix)


def parse(text: str) -> tuple[list[tuple[re.Pattern[str], list[str]]], list[str]]:
    rules, problems = [], []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split(" #")[0].strip()
        if not line or line.startswith("#"):
            continue
        pattern, *owners = line.split()
        if not owners or not all(o.startswith("@") or "@" in o for o in owners):
            problems.append(
                f"{CODEOWNERS}:{number}: `{pattern}` has no owner (`@user`, `@org/team` or an e-mail address)"
            )
            continue
        rules.append((pattern_regex(pattern), owners))
    return rules, problems


def owners_of(path: str, rules: list[tuple[re.Pattern[str], list[str]]]) -> list[str]:
    owners: list[str] = []
    for regex, found in rules:
        if regex.match(path):
            owners = found  # the last match wins
    return owners


def tracked(root: str) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=True,
        cwd=root,
    )
    return [p for p in out.stdout.split("\0") if p]


def _is_guarded_name(path: str) -> bool:
    normalized = PurePosixPath(path).as_posix()
    name_lower = PurePosixPath(normalized).name.lower()
    return normalized not in EXEMPT_EXACT_PATHS and (
        name_lower in GUARDED_NAMES_LOWER or name_lower.startswith(AIDER_PREFIX)
    )


def _in_guarded_dir(path: str) -> bool:
    normalized = PurePosixPath(path).as_posix()
    if normalized.startswith(GUARDED_ROOT_PREFIXES):
        return True
    return any(part.lower() in GUARDED_DIR_SEGMENTS_LOWER for part in PurePosixPath(normalized).parts[:-1])


def dependency_lockfiles(paths: list[str]) -> list[str]:
    return [p for p in paths if is_dependency_lockfile(p)]


def guarded(paths: list[str]) -> list[str]:
    return [p for p in paths if _is_guarded_name(p) or _in_guarded_dir(p) or is_dependency_lockfile(p)]


def _extract_hook_files_regex(pre_commit_text: str, hook_id: str) -> str | None:
    """Return the `files:` regex string for `hook_id` in `.pre-commit-config.yaml`, or None."""
    in_hook = False
    for raw in pre_commit_text.splitlines():
        stripped = raw.strip()
        if stripped.startswith("- id:"):
            in_hook = stripped == f"- id: {hook_id}"
            continue
        if in_hook and stripped.startswith("files:"):
            val = stripped.removeprefix("files:").strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            return val
    return None


def check_pre_commit_sync(pre_commit_text: str) -> list[str]:
    """Verify `.pre-commit-config.yaml` hook `files:` regexes match every canonical protected sample path."""
    problems: list[str] = []
    targets = (
        ("codeowners", codeowners_sample_paths()),
        ("hidden-chars", hidden_chars_sample_paths()),
    )
    for hook_id, samples in targets:
        raw_regex = _extract_hook_files_regex(pre_commit_text, hook_id)
        if not raw_regex:
            problems.append(f"{PRE_COMMIT_CONFIG}: hook `{hook_id}` is missing a `files:` regex")
            continue
        try:
            compiled = re.compile(raw_regex)
        except re.error as exc:
            problems.append(f"{PRE_COMMIT_CONFIG}: hook `{hook_id}` has invalid `files:` regex: {exc}")
            continue
        for sample in samples:
            if not compiled.search(sample):
                problems.append(
                    f"{PRE_COMMIT_CONFIG}: hook `{hook_id}` `files:` regex does not match `{sample}` "
                    "(sync with tools/gates/protected_patterns.py)"
                )
    return problems


def check(text: str, paths: list[str]) -> list[str]:
    rules, problems = parse(text)
    for path in PROTECTED + guarded(paths):
        owners = owners_of(path, rules)
        if owners != [MAINTAINER]:
            shown = " ".join(owners) if owners else "nobody"
            problems.append(
                f"{path}: owned by {shown}, expected only {MAINTAINER} ({CODEOWNERS}: the last matching line wins)"
            )
    for path in dependency_lockfiles(paths):
        if not agent_config.classify(path):
            problems.append(f"{path}: dependency lockfile is not classified by tools/gates/agent_config.py")
    return problems


def main() -> int:
    root = repo_root()
    path = root / CODEOWNERS
    if not path.is_file():
        print(f"codeowners: {CODEOWNERS} is missing", file=sys.stderr)
        return 1
    paths = tracked(str(root))
    problems = check(path.read_text(encoding="utf-8"), paths)
    pre_commit_path = root / PRE_COMMIT_CONFIG
    if pre_commit_path.is_file():
        problems += check_pre_commit_sync(pre_commit_path.read_text(encoding="utf-8"))
    return report(
        "codeowners", sorted(set(problems)), len(PROTECTED) + len(guarded(paths)), "See tools/gates/codeowners.py."
    )


if __name__ == "__main__":
    sys.exit(main())
