# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Agent files: syncs shared skills, CLAUDE.md/GEMINI.md imports, and enforces byte-size budgets.

Usage: agent_files.py [--check]

Contributors use different coding agents, and each looks for skills in its own directory: `.agents/skills/` (Codex,
Cursor, Windsurf, Amp and others), `.claude/skills/` (Claude Code) and `.github/skills/` (Copilot). Each skill text
lives once in `tools/agent_files/<skill>.md`; this script writes it to the three directories.
`--check` reports every copy that is missing, differs, or exceeds the size budget and changes nothing (pre-commit, CI).

No symlinks: git checks a committed symlink out as a text file on Windows without developer mode, and some agents
refuse to write through one (research/43-agent-harnesses.md).

Instruction imports: when root `AGENTS.md` exists, this script keeps root `CLAUDE.md` and `GEMINI.md` at `@AGENTS.md`,
and keeps a one-line `CLAUDE.md` (`@AGENTS.md`) next to every nested `AGENTS.md` (`engine/backends/<name>/AGENTS.md`,
`app/AGENTS.md`). Every other supported agent reads `AGENTS.md` directly; Aider uses `.aider.conf.yml`.

Size budgets prevent silent truncation in Codex (`project_doc_max_bytes` = 32 KiB combined chain) and rule-file caps in
Antigravity/Windsurf, and keep context bloat in check (research/43-agent-harnesses.md, arXiv:2602.11988):
- Root `AGENTS.md` <= 16 KiB
- Any root-to-nested `AGENTS.md` chain <= 28 KiB
- Any skill template `tools/agent_files/<skill>.md` <= 12 KiB
"""

import subprocess
import sys
from pathlib import Path

from common import repo_root

SKILLS = (
    "optimize-for-hardware",
    "research-before-building",
    "add-a-model",
    "app-design",
    "local-tool-design",
    "agent-files",
    "security-audit",
    "deep-code-audit",
)
TEMPLATE_DIR = Path("tools/agent_files")
SKILL_DIRS = (".agents/skills", ".claude/skills", ".github/skills")
IMPORT_LINE = "@AGENTS.md\n"
SKIP_PREFIXES = ("engine/third_party/", "work/")

MAX_ROOT_BYTES = 16 * 1024
MAX_CHAIN_BYTES = 28 * 1024
MAX_SKILL_BYTES = 12 * 1024


def nested_instruction_files(root: Path) -> list[str]:
    """Tracked or new AGENTS.md files below the root, relative to it."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=True,
        cwd=root,
    )
    return sorted(
        f
        for f in out.stdout.split("\0")
        if f and f.endswith("/AGENTS.md") and not f.startswith(SKIP_PREFIXES) and (root / f).is_file()
    )


def expected_files(root: Path) -> dict[str, str]:
    """Path (relative to the root) -> content every generated file must have."""
    files = {}
    for skill in SKILLS:
        text = (root / TEMPLATE_DIR / f"{skill}.md").read_text(encoding="utf-8")
        files.update({f"{d}/{skill}/SKILL.md": text for d in SKILL_DIRS})
    if (root / "AGENTS.md").is_file():
        files["CLAUDE.md"] = IMPORT_LINE
        files["GEMINI.md"] = IMPORT_LINE
    for agents in nested_instruction_files(root):
        files[str(Path(agents).with_name("CLAUDE.md"))] = IMPORT_LINE
    return files


def size_errors(root: Path) -> list[str]:
    """Check byte-size caps on root AGENTS.md, root+nested chains, and skill templates."""
    errors = []
    root_path = root / "AGENTS.md"
    root_bytes = root_path.stat().st_size if root_path.is_file() else 0
    if root_bytes > MAX_ROOT_BYTES:
        errors.append(f"AGENTS.md is {root_bytes} B (limit {MAX_ROOT_BYTES} B / 16 KiB)")
    for rel in nested_instruction_files(root):
        chain_bytes = root_bytes
        cur = Path(rel).parent
        ancestors = [cur, *cur.parents]
        for ancestor in ancestors:
            if ancestor == Path("."):
                continue
            cand = root / ancestor / "AGENTS.md"
            if cand.is_file():
                chain_bytes += cand.stat().st_size
        if chain_bytes > MAX_CHAIN_BYTES:
            errors.append(f"AGENTS.md + {rel} chain is {chain_bytes} B (limit {MAX_CHAIN_BYTES} B / 28 KiB)")
    for skill in SKILLS:
        src = root / TEMPLATE_DIR / f"{skill}.md"
        if src.is_file():
            nbytes = src.stat().st_size
            if nbytes > MAX_SKILL_BYTES:
                errors.append(f"{TEMPLATE_DIR / f'{skill}.md'} is {nbytes} B (limit {MAX_SKILL_BYTES} B / 12 KiB)")
    return errors


def extra_errors(root: Path) -> list[str]:
    """Report unindexed templates in tools/agent_files/ and orphan skill directories."""
    errors: list[str] = []
    known = set(SKILLS)
    tpl_dir = root / TEMPLATE_DIR
    if tpl_dir.is_dir():
        for path in sorted(tpl_dir.glob("*.md")):
            if path.stem not in known:
                errors.append(f"{TEMPLATE_DIR / path.name} is not listed in SKILLS")
    for rel_dir in SKILL_DIRS:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for entry in sorted(base.iterdir()):
            if entry.is_dir() and entry.name not in known:
                errors.append(f"{rel_dir}/{entry.name} is an orphan skill directory not in SKILLS")
    return errors


def stale(root: Path, files: dict[str, str]) -> list[str]:
    bad = []
    for rel, text in files.items():
        path = root / rel
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            bad.append(rel)
    return bad


def main(argv: list[str]) -> int:
    check = "--check" in argv
    root = repo_root()
    files = expected_files(root)
    bad = stale(root, files)
    oversized = size_errors(root)
    extras = extra_errors(root)
    if check:
        for rel in bad:
            print(f"agent_files: {rel} is missing or differs from its source", file=sys.stderr)
        for err in oversized:
            print(f"agent_files: size limit exceeded: {err}", file=sys.stderr)
        for err in extras:
            print(f"agent_files: {err}", file=sys.stderr)
        if bad:
            print("Run: python3 tools/gates/agent_files.py", file=sys.stderr)
        if bad or oversized or extras:
            return 1
        print(f"agent_files: ok ({len(files)} checked)")
        return 0
    for rel in bad:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(files[rel], encoding="utf-8")
        print(f"agent_files: wrote {rel}")
    for err in oversized:
        print(f"agent_files: size limit exceeded: {err}", file=sys.stderr)
    for err in extras:
        print(f"agent_files: {err}", file=sys.stderr)
    if oversized or extras:
        return 1
    print(f"agent_files: {len(files)} files up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
