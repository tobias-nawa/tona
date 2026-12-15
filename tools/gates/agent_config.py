# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Agent-configuration gate: a pull request from outside the maintainer team does not touch files that run code or
instruct an agent on the machine of whoever checks the change out.

Usage: agent_config.py [--base REF] [--files FILE...]
       The changed files come from --files, else from `git diff --name-only REF...HEAD` (REF defaults to the
       environment variable PR_BASE). The author's relation to the repository comes from the environment variable
       PR_AUTHOR_ASSOCIATION (the `author_association` field GitHub sets on the pull request: OWNER, MEMBER,
       COLLABORATOR, CONTRIBUTOR, FIRST_TIME_CONTRIBUTOR, NONE) and PR_AUTHOR (the login). Allowed without a finding:
       the associations named in AGENT_CONFIG_ALLOWED (default OWNER), and `dependabot[bot]` for the pins in
       workflows and .pre-commit-config.yaml. An empty or unknown value counts as an outsider.

Why: a repository file such as `.mcp.json`, `.claude/settings.json` (hooks), `.cursor/`, `.vscode/tasks.json` or
`.devcontainer/` is started by the tool, with the rights of the user, as soon as the folder is opened (Snyk ToxicSkills,
2026-02). Files that only instruct agents (AGENTS.md, CLAUDE.md,
skills) are read with the authority of a system prompt. Review of the text cannot see every trick, so the change is
refused for outsiders and the maintainer writes it (or reimplements it) from the described intent.

Mechanism, in two layers: this gate is the CI job `agent-config` (a required check of the `main` ruleset), and
`.github/CODEOWNERS` assigns the same paths to the maintainer, so that the review is required once a second maintainer
exists (docs/contribute/github.md). The association is GitHub's, not the pull request's text: nobody can set it.
What it cannot catch: code that runs through a path not on the list (a new build script someone then runs), content
inside an allowed file, and a maintainer account that is itself compromised.
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import PurePosixPath

from common import repo_root, report
from protected_patterns import (
    AGENT_DIR_SEGMENTS_LOWER,
    AGENT_RULE_FILENAMES_LOWER,
    AIDER_PREFIX,
    EDITOR_HOOK_DIR_SEGMENTS_LOWER,
    EXEMPT_EXACT_PATHS,
    INSTRUCTION_FILENAMES_LOWER,
    LINTER_CONFIG_FILENAMES_LOWER,
    TEST_SECURITY_CONFIG_FILENAMES_LOWER,
    dir_segments_regex,
    exact_names_regex,
)

# (pattern on the repo-relative path, what it is). The first match names the finding.
EXECUTED = [
    (r"(^|/)\.?mcp\.json$", "MCP server configuration"),
    (
        r"(^|/)\.claude/(settings[^/]*\.json|hooks/|commands/|agents/)",
        "Claude Code settings, hooks, commands or agents",
    ),
    (dir_segments_regex(AGENT_DIR_SEGMENTS_LOWER - {".claude", ".agents"}), "agent configuration folder"),
    (dir_segments_regex(EDITOR_HOOK_DIR_SEGMENTS_LOWER), "editor, devcontainer, or git hooks configuration"),
    (r"(^|/)\.devcontainer\.json$", "dev container (runs commands on create)"),
    (r"(^|/)\.envrc$", "direnv script"),
    (r"^\.pre-commit-config\.yaml$", "pre-commit hooks (run on every commit of everyone)"),
    (r"(^|/)\.?justfile$", "justfile (task runner commands)"),
    (r"^\.github/", "GitHub repository configuration, workflow, or template"),
    (r"^engine/layers\.toml$", "code gate or linter configuration"),
    (r"^engine/cmake/hardening\.cmake$", "release binary hardening CMake configuration"),
    (exact_names_regex(LINTER_CONFIG_FILENAMES_LOWER), "code gate or linter configuration"),
    (exact_names_regex(TEST_SECURITY_CONFIG_FILENAMES_LOWER), "test, coverage, or security linter configuration"),
    (r"^scripts/(gpu.*|desktop_guard\.py)$", "GPU queue, status, or desktop guard script"),
    (r"^scripts/ci-[^/]+\.sh$", "CI helper script"),
    (r"^scripts/ci-windows-toolchain\.ps1$", "CI Windows toolchain script"),
    (r"^scripts/pr-base\.sh$", "CI pull request base resolver"),
    (r"^scripts/go\.sh$", "Go toolchain download and runner script"),
    (r"^scripts/setup\.sh$", "developer setup script"),
    (r"^scripts/install\.(sh|ps1)$", "installer script"),
    (r"^scripts/install-local\.sh$", "local developer installer script"),
    (r"^scripts/tona-service\.sh$", "service management script"),
    (r"^scripts/release", "release build or packaging script"),
    (r"^scripts/(ios-testflight\.sh|play-upload\.py)$", "mobile release upload script"),
    (r"^scripts/github-setup\.sh$", "repository settings script"),
    (r"^scripts/build-[^/]+\.sh$", "build helper script"),
    (r"^scripts/fuzz\.sh$", "CI fuzzing harness script"),
    (r"^scripts/test-[^/]+\.sh$", "CI integration test script"),
    (r"^scripts/golden(?:-server)?\.sh$", "golden verification script"),
    (r"^scripts/diag-clean\.sh$", "toolchain diagnostic cleanup script"),
    (r"^scripts/debug-setup\.sh$", "privileged GPU debug setup script"),
    (r"^scripts/pdfium\.sh$", "PDFium download and install script"),
    (r"^scripts/sync-labels\.sh$", "repository label sync script"),
    (r"(^|/)go\.work(\.sum)?$", "Go workspace file (overrides module resolution)"),
    (r"^mobile/android/gradlew(\.bat)?$", "Android Gradle wrapper script"),
    (r"^mobile/android/gradle/", "Android Gradle wrapper or version catalog"),
    (r"^mobile/android/buildSrc/", "Android Gradle buildSrc build logic"),
    (r"^mobile/android/.*\.gradle(?:\.kts)?$", "Android Gradle build or settings script"),
    (r"^mobile/android/gradle\.properties$", "Android Gradle properties"),
    (
        r"^mobile/ios/(project\.ya?ml|Package(?:@swift-[^/]+)?\.swift|ExportOptions-AppStore\.plist)$",
        "iOS build or App Store export config",
    ),
    (r"^toolchain/", "pinned toolchain manifest or lockfile"),
    (r"^tools/gates/", "code gate script"),
    (r"(^|/)conftest\.py$", "pytest conftest fixture (runs on test collection)"),
    (r"(^|/)[^/]*requirements[^/]*\.txt$", "pinned Python requirements file"),
    (r"(^|/)[^/]*\.lock(?:\.toml)?$", "pinned dependency lockfile"),
    (r"^app/uitest/setup_browser\.py$", "UI test browser installer script"),
    (r"^tools/(pr_bot|issue_bot|author_verified)\.py$", "privileged repository automation script"),
    (
        r"^tools/(select_rules|select_checks|select_cmake|select_graph|hw_status_report)\.py$",
        "CI check selection or hardware status script",
    ),
    (r"^tools/(check_hardening|gen_app_icons|gen_installer_data|gen_offer_data)\.py$", "CI or build helper script"),
    (r"^release/", "release signing public key or metadata"),
]
_AGENT_RULE_ALTS = "|".join(re.escape(n) for n in sorted(AGENT_RULE_FILENAMES_LOWER))
INSTRUCTIONS = [
    (exact_names_regex(INSTRUCTION_FILENAMES_LOWER - {"skill.md"}), "agent instruction file"),
    (exact_names_regex({"skill.md"}), "skill"),
    (dir_segments_regex({".claude", ".agents"}), "agent folder"),
    (r"^tools/agent_files/", "skill source"),
    (r"^docs/contribute/optimize-for-your-hardware\.md$", "hardware optimization agent instructions"),
    (rf"(^|/)(?:{_AGENT_RULE_ALTS}|{re.escape(AIDER_PREFIX)}[^/]*)$", "rules file of an agent"),
]
# Case-insensitive matching closes case-folding bypasses on macOS/Windows; exact docs/agents.md is exempted below.
RULES = [(re.compile(p, re.IGNORECASE), what) for p, what in EXECUTED + INSTRUCTIONS]


def classify(path: str) -> str | None:
    """What kind of agent-run or agent-read file this path is, or None."""
    normalized = PurePosixPath(path).as_posix()
    if normalized in EXEMPT_EXACT_PATHS:
        return None
    for pattern, what in RULES:
        if pattern.search(normalized):
            return what
    return None


# Dependabot bumps the pins in these (docs/contribute/github.md); a person cannot register a login ending in [bot].
BOT = "dependabot[bot]"
BOT_PATHS = (".pre-commit-config.yaml", ".github/workflows/")
BOT_EXACT_PATHS = frozenset(
    {
        "tools/gates/requirements.txt",
        "tools/gates/requirements-tidy-macos.txt",
        "tools/tests/requirements.txt",
    }
)


def _is_bot_allowed(path: str) -> bool:
    normalized = PurePosixPath(path).as_posix()
    return normalized in BOT_EXACT_PATHS or normalized.startswith(BOT_PATHS)


def check(paths: list[str], association: str, allowed: set[str], author: str = "") -> list[str]:
    if association.upper() in allowed:
        return []
    if author == BOT:
        paths = [p for p in paths if not _is_bot_allowed(p)]
    return [
        f"{path}: {what}; only the maintainer changes it (author association: {association or 'unknown'})"
        for path in paths
        if (what := classify(path))
    ]


def changed_files(base: str) -> list[str]:
    out = subprocess.run(
        ["git", "diff", "-z", "--name-only", "--no-renames", f"{base}...HEAD"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=True,
        cwd=repo_root(),
    )
    return [p for p in out.stdout.split("\0") if p]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default=os.environ.get("PR_BASE", ""))
    parser.add_argument("--files", nargs="*")
    args = parser.parse_args(argv)
    if args.files is None and not args.base:
        print("agent_config: give --files or --base (or PR_BASE)", file=sys.stderr)
        return 2
    paths = args.files if args.files is not None else changed_files(args.base)
    allowed = {a.strip().upper() for a in os.environ.get("AGENT_CONFIG_ALLOWED", "OWNER").split(",") if a.strip()}
    association = os.environ.get("PR_AUTHOR_ASSOCIATION", "")
    author = os.environ.get("PR_AUTHOR", "")
    return report(
        "agent_config",
        check(paths, association, allowed, author),
        len(paths),
        "See the header of tools/gates/agent_config.py; describe what you need in the issue instead.",
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
