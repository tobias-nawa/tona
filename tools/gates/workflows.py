# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Workflow gate: the patterns in .github/workflows/ that zizmor does not reject.

Usage: workflows.py [FILE...]  (no arguments: all tracked workflow files)

Rules, with the reason (GitHub Docs, "Secure use": https://docs.github.com/en/actions/reference/security/secure-use):
- `statuses: write` (also `permissions: write-all`): a workflow that can set commit statuses could post
  `maintainer-verify`, the required check that only a maintainer sets after a local GPU run
  (docs/contribute/verification.md).
- `self-hosted` runners: they are not ephemeral, so code from a pull request can persist on the maintainer's machine.
- `${{ github.event.* }}` inside `run:`: the value is pasted into the shell script before it runs, so a title or branch
  name of a pull request becomes code. Pass it through `env:` instead. zizmor only flags the fields it knows to be
  attacker-controlled; this gate refuses the whole class so nobody has to judge.

- an action, API host, API key variable or command line tool that sends repository or pull request content to an LLM
  service: `anthropics/claude-code-action`, `run-gemini-cli`, Copilot and Codex actions, `api.anthropic.com`,
  `OPENAI_API_KEY`, `npm i -g @anthropic-ai/claude-code`. The text of issues and pull requests comes from outsiders;
  a model that reads it with a token in reach can be told to leak the token ("Comment and Control", 2026-04; see
  docs/maintain/maintainer.md: no bot reads outsider text). Reviews are done by a human, locally. The list is a floor,
  not a proof: an unknown vendor needs a new line here, and a script that calls a service from a file the workflow
  runs is not seen.

- `pull_request_target` together with the head of the pull request (`pull_request.head`, `github.head_ref`,
  `refs/pull/`): that trigger runs with a write token and secrets, so it may only look at the base branch
  (GitHub Security Lab, "Preventing pwn requests"). zizmor reports the trigger itself (`dangerous-triggers`); the one
  workflow that needs it, .github/workflows/pr-bot.yml, carries a documented `zizmor: ignore`; this rule keeps the
  head out of it.

Covered by zizmor already (v1.31.1, .pre-commit-config.yaml) and therefore not repeated here: `pull_request_target`,
`workflow_run`, unpinned actions, missing `persist-credentials: false`.
"""

import re
import sys

from common import gate_files, repo_root, report

WORKFLOW_DIR = ".github/workflows/"
EVENT_IN_EXPRESSION = re.compile(r"\$\{\{(?:(?!\}\}).)*?\bgithub(?:\.event\b|\s*\[\s*['\"]event['\"]\s*\])", re.DOTALL)
STATUSES_WRITE = re.compile(r"(?:^|[\s{,])['\"]?statuses['\"]?\s*:\s*['\"]?write\b")
WRITE_ALL = re.compile(r"(?:^|[\s{,])['\"]?permissions['\"]?\s*:\s*['\"]?write-all\b")
SELF_HOSTED = re.compile(r"\bself-hosted\b")
LLM_ACTION = re.compile(
    r"\buses\s*:\s*['\"]?(?:anthropics/|google-github-actions/run-gemini-cli|google-gemini/|openai/|github/copilot|"
    r"github/gh-aw|githubnext/|actions/ai-inference|coderabbitai/|qodo-ai/|codium-ai/|sourcegraph/cody|continuedev/|"
    r"aider-ai/|paul-gauthier/|cline/|all-hands-ai/|openhands|sweepai/|mistralai/|ollama/)",
    re.IGNORECASE,
)
LLM_TEXT = re.compile(
    r"api\.anthropic\.com|api\.openai\.com|generativelanguage\.googleapis\.com|aiplatform\.googleapis\.com|"
    r"models\.github\.ai|models\.inference\.ai\.azure\.com|api\.mistral\.ai|api\.groq\.com|openrouter\.ai|"
    r"api\.deepseek\.com|api\.x\.ai|bedrock-runtime|"
    r"\b(?:ANTHROPIC|OPENAI|GEMINI|MISTRAL|GROQ|OPENROUTER|DEEPSEEK)_API_KEY\b|"
    r"@anthropic-ai/|@openai/codex|@google/gemini-cli|@github/copilot|pip3?\s+install\s+[^\n]*\b(?:anthropic|openai)\b",
    re.IGNORECASE,
)
ON_KEY = re.compile(r"^(\s*)(?:['\"]?on['\"]?)\s*:(.*)$")
TARGET_TRIGGER_KEY = re.compile(r"^\s*(?:-\s+)?['\"]?pull_request_target['\"]?\s*(?::|$)")
TARGET_TRIGGER_WORD = re.compile(r"\bpull_request_target\b")
PULL_REQUEST_HEAD = re.compile(
    r"\bpull_request(?:['\"]\s*\])?(?:\.head\b|\s*\[\s*['\"]head['\"]\s*\])"
    r"|\bgithub(?:\.head_ref\b|\s*\[\s*['\"]head_ref['\"]\s*\])"
    r"|refs/pull/"
    r"|\bworkflow_run(?:['\"]\s*\])?(?:\.head|\s*\[\s*['\"]head(?:_branch|_sha|_repository)?['\"]\s*\])"
)
RUN_KEY = re.compile(r"^(\s*(?:-\s+)?)['\"]?run['\"]?\s*:\s*(.*)$")
BLOCK_SCALAR_HEAD = re.compile(r"^[|>](?:[+-]?\d*|\d*[+-]?)\s*(#.*)?$")


def strip_comment(line: str) -> str:
    return re.sub(r"(^|\s)#.*$", "", line)


def has_target_trigger(lines: list[str], in_run: set[int]) -> bool:
    """Whether the workflow declares `pull_request_target` in scalar, sequence, or mapping form."""
    i = 0
    while i < len(lines):
        if i in in_run:
            i += 1
            continue
        clean = strip_comment(lines[i])
        match = ON_KEY.match(clean)
        if match:
            if TARGET_TRIGGER_WORD.search(match.group(2)):
                return True
            on_indent = len(match.group(1))
            i += 1
            while i < len(lines):
                sub = strip_comment(lines[i])
                stripped = sub.strip()
                if not stripped:
                    i += 1
                    continue
                indent = len(sub) - len(sub.lstrip())
                if indent > on_indent or (indent == on_indent and stripped.startswith(("-", "]"))):
                    if TARGET_TRIGGER_WORD.search(sub):
                        return True
                    i += 1
                    continue
                break
            continue
        if TARGET_TRIGGER_KEY.match(clean):
            return True
        i += 1
    return False


def _has_closing_quote(text: str, quote: str) -> bool:
    """Whether `text` closes an open YAML single- or double-quoted scalar."""
    i = 0
    while i < len(text):
        ch = text[i]
        if quote == '"' and ch == "\\":
            i += 2
            continue
        if ch == quote:
            if quote == "'" and i + 1 < len(text) and text[i + 1] == "'":
                i += 2
                continue
            return True
        i += 1
    return False


def _consume_quoted_run(lines: list[str], i: int, key_indent: int, quote: str) -> tuple[int, list[str], set[int]]:
    found: set[int] = set()
    block_lines: list[str] = []
    while i < len(lines):
        raw = lines[i]
        if not raw.strip() or len(raw) - len(raw.lstrip()) >= key_indent:
            found.add(i)
            block_lines.append(raw)
            i += 1
            if _has_closing_quote(raw, quote):
                break
            continue
        break
    return i, block_lines, found


def collect_run_blocks(lines: list[str]) -> tuple[set[int], list[tuple[int, str]]]:
    """Return (indices inside `run:` values, [(0-based start line, joined value text)])."""
    found: set[int] = set()
    blocks: list[tuple[int, str]] = []
    i = 0
    while i < len(lines):
        match = RUN_KEY.match(lines[i])
        if not match:
            i += 1
            continue
        start = i
        key_indent = len(match.group(1))
        rest = match.group(2)
        found.add(start)
        block_lines = ["" if BLOCK_SCALAR_HEAD.match(rest) else rest]
        i += 1
        if rest and rest[0] in ('"', "'") and not _has_closing_quote(rest[1:], rest[0]):
            i, extra_lines, extra_found = _consume_quoted_run(lines, i, key_indent, rest[0])
            found |= extra_found
            block_lines += extra_lines
        else:
            while i < len(lines):
                raw = lines[i]
                if not raw.strip() or len(raw) - len(raw.lstrip()) > key_indent:
                    found.add(i)
                    block_lines.append(raw)
                    i += 1
                    continue
                break
        blocks.append((start, "\n".join(block_lines)))
    return found, blocks


def run_lines(lines: list[str]) -> set[int]:
    """Indices of the lines that belong to a `run:` value, inline or as a block."""
    return collect_run_blocks(lines)[0]


def check_file(name: str, text: str) -> list[str]:
    lines = text.splitlines()
    in_run, blocks = collect_run_blocks(lines)
    problems = []
    target = has_target_trigger(lines, in_run)
    for n, raw in enumerate(lines):
        line = raw if n in in_run else strip_comment(raw)
        where = f"{name}:{n + 1}"
        if n not in in_run and (STATUSES_WRITE.search(line) or WRITE_ALL.search(line)):
            problems.append(f"{where}: `statuses: write` (or write-all); only a maintainer posts commit statuses")
        if SELF_HOSTED.search(line):
            problems.append(f"{where}: self-hosted runner; use GitHub-hosted runners for code from pull requests")
        if LLM_ACTION.search(line) or LLM_TEXT.search(line):
            problems.append(f"{where}: sends repository or pull request content to an LLM service; no model runs in CI")
        if target and PULL_REQUEST_HEAD.search(line):
            problems.append(f"{where}: a `pull_request_target` workflow must not touch the head of the pull request")
    for start, block_text in blocks:
        for m in EVENT_IN_EXPRESSION.finditer(block_text):
            line_no = start + block_text.count("\n", 0, m.start()) + 1
            problems.append(
                f"{name}:{line_no}: github.event.* inside `run:`; pass it through `env:` and use the variable"
            )
    return problems


def main() -> int:
    root = repo_root()
    files, _ = gate_files(sys.argv[1:], (".yml", ".yaml"))
    files = [f for f in files if f.startswith(WORKFLOW_DIR)]
    problems = []
    for f in files:
        problems += check_file(f, (root / f).read_text(encoding="utf-8"))
    return report("workflows", problems, len(files), "See the header of tools/gates/workflows.py.")


if __name__ == "__main__":
    sys.exit(main())
