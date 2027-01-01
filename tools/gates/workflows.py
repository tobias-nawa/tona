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

- plain `actions/cache` (and `actions/cache/save` without a `push` + `refs/heads/main` guard) on large dependency or
  compiler cache paths (`~/.cache/pip`, `~/.cache/pre-commit`, `~/.gradle`, `~/.m2`,
  `~/Library/Caches/org.swift.swiftpm`, `work/go`, `work/pdfium`, `~/go/pkg/mod`, `~/.cache/go-build`, `ccache`):
  pull request runs share the 10 GB repository cache limit and would evict `main` entries (workflows_cache.py).

Covered by zizmor already (v1.31.1, .pre-commit-config.yaml) and therefore not repeated here: `pull_request_target`,
`workflow_run`, unpinned actions, missing `persist-credentials: false`.
"""

import re
import sys

from common import gate_files, repo_root, report
from workflows_cache import check_text as check_cache_text
from workflows_cache import check_yaml_step as check_cache_yaml_step

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]

WORKFLOW_DIR = ".github/workflows/"
EVENT_ACCESS = re.compile(r"\bgithub(?:\.event\b|\s*\[\s*['\"]event['\"]\s*\])", re.IGNORECASE)
STATUSES_WRITE = re.compile(r"(?:^|[\s{,])['\"]?statuses['\"]?\s*:\s*['\"]?write\b")
WRITE_ALL = re.compile(r"(?:^|[\s{,])['\"]?permissions['\"]?\s*:\s*['\"]?write-all\b")
PERMS_KEY_HEAD = re.compile(r"^(\s*(?:-\s+)?)['\"]?permissions['\"]?\s*:(?:\s*[|>][+-0-9]*)?$")
STATUSES_KEY_HEAD = re.compile(r"^(\s*(?:-\s+)?)['\"]?statuses['\"]?\s*:(?:\s*[|>][+-0-9]*)?$")
WRITE_ALL_VALUE = re.compile(r"^['\"]?write-all['\"]?$")
WRITE_VALUE = re.compile(r"^['\"]?write['\"]?$")
SELF_HOSTED = re.compile(r"\bself-hosted\b", re.IGNORECASE)
LLM_ACTION_PREFIXES = (
    r"anthropics/|google-github-actions/run-gemini-cli|google-gemini/|openai/|github/copilot|"
    r"github/gh-aw|githubnext/|actions/ai-inference|coderabbitai/|qodo-ai/|codium-ai/|sourcegraph/cody|continuedev/|"
    r"aider-ai/|paul-gauthier/|cline/|all-hands-ai/|openhands|sweepai/|mistralai/|ollama/"
)
LLM_ACTION = re.compile(r"\buses\s*:\s*['\"]?(?:" + LLM_ACTION_PREFIXES + r")", re.IGNORECASE)
LLM_ACTION_REF = re.compile(r"^(?:" + LLM_ACTION_PREFIXES + r")", re.IGNORECASE)
LLM_TEXT = re.compile(
    r"api\.anthropic\.com|api\.openai\.com|generativelanguage\.googleapis\.com|aiplatform\.googleapis\.com|"
    r"models\.github\.ai|models\.inference\.ai\.azure\.com|api\.mistral\.ai|api\.groq\.com|openrouter\.ai|"
    r"api\.deepseek\.com|api\.x\.ai|bedrock-runtime|"
    r"\b(?:ANTHROPIC|OPENAI|GEMINI|MISTRAL|GROQ|OPENROUTER|DEEPSEEK)_API_KEY\b|"
    r"@anthropic-ai/|@openai/codex|@google/gemini-cli|@github/copilot|pip3?\s+install\s+[^\n]*\b(?:anthropic|openai)\b",
    re.IGNORECASE,
)
ON_KEY = re.compile(r"^(\s*)['\"]?on['\"]?\s*:(.*)$")
TARGET_TRIGGERS = frozenset({"pull_request_target", "workflow_run"})
TARGET_TRIGGER_KEY = re.compile(r"^\s*(?:-\s+)?['\"]?(?:pull_request_target|workflow_run)['\"]?\s*(?::|$)")
TARGET_TRIGGER_WORD = re.compile(r"\b(?:pull_request_target|workflow_run)\b")
PULL_REQUEST_HEAD = re.compile(
    r"\bpull_request(?:['\"]\s*\])?(?:\.head\b|\s*\[\s*['\"]head['\"]\s*\])"
    r"|\bgithub(?:\.head_ref\b|\s*\[\s*['\"]head_ref['\"]\s*\])"
    r"|refs/pull/"
    r"|\bworkflow_run(?:['\"]\s*\])?(?:\.head|\s*\[\s*['\"]head(?:_branch|_sha|_repository)?['\"]\s*\])",
    re.IGNORECASE,
)
RUN_KEY = re.compile(r"^(\s*(?:-\s+)?)['\"]?run['\"]?\s*:\s*(.*)$")
FLOW_RUN_KEY = re.compile(r"[{,]\s*['\"]?run['\"]?\s*:\s*(.*)$")
BLOCK_SCALAR_HEAD = re.compile(r"^[|>](?:[+-]?\d*|\d*[+-]?)(?:\s+#.*)?$")

MSG_STATUSES = "`statuses: write` (or write-all); only a maintainer posts commit statuses"
MSG_SELF_HOSTED = "self-hosted runner; use GitHub-hosted runners for code from pull requests"
MSG_LLM = "sends repository or pull request content to an LLM service; no model runs in CI"
MSG_PR_HEAD = "a `pull_request_target` or `workflow_run` workflow must not touch the head of the pull request"
MSG_EVENT_RUN = "github.event.* inside `run:`; pass it through `env:` and use the variable"
MSG_TIMEOUT = "job is missing a positive `timeout-minutes` limit"


def strip_comment(line: str) -> str:
    """Strip a YAML comment outside quoted scalars in linear time."""
    quote: str | None = None
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if quote == '"':
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                quote = None
        elif quote == "'":
            if ch == "'":
                if i + 1 < n and line[i + 1] == "'":
                    i += 2
                    continue
                quote = None
        elif ch in ('"', "'") and (i == 0 or line[i - 1] in " \t:[{,-"):
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1].isspace()):
            return line[:i]
        i += 1
    return line


def _find_expr_end(text: str, start: int) -> int:
    """Return index of closing `}}` starting at `start`, skipping `'...'` literals (with `''` escapes)."""
    i = start
    n = len(text)
    in_single = False
    while i < n:
        ch = text[i]
        if in_single:
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
        elif ch == "'":
            in_single = True
        elif text.startswith("}}", i):
            return i
        i += 1
    return -1


def _find_event_expressions(text: str) -> list[int]:
    """Return start offsets of `${{ ... github.event ... }}` expressions in linear time."""
    offsets: list[int] = []
    pos = 0
    n = len(text)
    while pos < n:
        start = text.find("${{", pos)
        if start == -1:
            break
        end = _find_expr_end(text, start + 3)
        body = text[start + 3 :] if end == -1 else text[start + 3 : end]
        if EVENT_ACCESS.search(body):
            offsets.append(start)
        if end == -1:
            break
        pos = end + 2
    return offsets


def has_target_trigger(lines: list[str], in_run: set[int]) -> bool:
    """Whether the workflow declares `pull_request_target` or `workflow_run` in scalar, sequence, or mapping form."""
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


def _closing_quote_index(text: str, quote: str) -> int:
    """Index of the unescaped closing quote in `text`, or -1 when still open."""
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
            return i
        i += 1
    return -1


def _consume_quoted_run(lines: list[str], i: int, quote: str) -> tuple[int, list[str], set[int]]:
    """Continue a multiline quoted `run:` scalar until its unescaped closing quote."""
    found: set[int] = set()
    block_lines: list[str] = []
    while i < len(lines):
        raw = lines[i]
        found.add(i)
        i += 1
        end = _closing_quote_index(raw, quote)
        if end != -1:
            block_lines.append(raw[:end])
            break
        block_lines.append(raw)
    return i, block_lines, found


def _flow_plain_scalar(text: str) -> str:
    """Read an unquoted YAML flow scalar up to `,` or `}` outside `${{ ... }}`."""
    i = 0
    n = len(text)
    while i < n:
        if text.startswith("${{", i):
            end = _find_expr_end(text, i + 3)
            i = n if end == -1 else end + 2
            continue
        if text[i] in (",", "}"):
            return text[:i]
        i += 1
    return text


def _extract_flow_run(rest: str, lines: list[str], next_i: int) -> tuple[int, list[str], set[int]]:
    if rest and rest[0] in ('"', "'"):
        end = _closing_quote_index(rest[1:], rest[0])
        if end != -1:
            return next_i, [rest[1 : 1 + end]], set()
        next_i, extra, extra_found = _consume_quoted_run(lines, next_i, rest[0])
        return next_i, [rest[1:], *extra], extra_found
    return next_i, [_flow_plain_scalar(rest)], set()


def _consume_block_run(lines: list[str], i: int, key_indent: int) -> tuple[int, list[str], set[int]]:
    found: set[int] = set()
    block_lines: list[str] = []
    while i < len(lines):
        raw = lines[i]
        if not raw.strip() or len(raw) - len(raw.lstrip()) > key_indent:
            found.add(i)
            block_lines.append(raw)
            i += 1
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
        if match:
            start = i
            key_indent = len(match.group(1))
            rest = match.group(2)
            found.add(start)
            i += 1
            if rest and rest[0] in ('"', "'"):
                end = _closing_quote_index(rest[1:], rest[0])
                if end != -1:
                    blocks.append((start, rest[1 : 1 + end]))
                    continue
                i, extra, extra_found = _consume_quoted_run(lines, i, rest[0])
                found |= extra_found
                blocks.append((start, "\n".join([rest[1:], *extra])))
                continue
            head = "" if BLOCK_SCALAR_HEAD.match(rest.strip()) else rest
            i, extra, extra_found = _consume_block_run(lines, i, key_indent)
            found |= extra_found
            blocks.append((start, "\n".join([head, *extra])))
            continue
        cleaned = strip_comment(lines[i])
        flow = FLOW_RUN_KEY.search(cleaned)
        if flow:
            start = i
            i, parts, extra_found = _extract_flow_run(flow.group(1), lines, i + 1)
            found |= extra_found
            blocks.append((start, "\n".join(parts)))
            continue
        i += 1
    return found, blocks


def run_lines(lines: list[str]) -> set[int]:
    """Indices of the lines that belong to a `run:` value, inline or as a block."""
    return collect_run_blocks(lines)[0]


def _next_content_line(lines: list[str], start: int, in_run: set[int]) -> tuple[int, str] | None:
    for j in range(start, len(lines)):
        if j in in_run:
            return None
        cleaned = strip_comment(lines[j]).rstrip()
        if cleaned.strip():
            return j, cleaned
    return None


def _check_multiline_permission(lines: list[str], n: int, clean: str, in_run: set[int]) -> int | None:
    if match := PERMS_KEY_HEAD.match(clean):
        value_re = WRITE_ALL_VALUE
    elif match := STATUSES_KEY_HEAD.match(clean):
        value_re = WRITE_VALUE
    else:
        return None
    nxt = _next_content_line(lines, n + 1, in_run)
    if nxt is None:
        return None
    idx, text = nxt
    if len(text) - len(text.lstrip()) > len(match.group(1)) and value_re.match(text.strip()):
        return idx + 1
    return None


def _check_text(name: str, text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    in_run, blocks = collect_run_blocks(lines)
    problems: list[tuple[str, str]] = []
    target = has_target_trigger(lines, in_run)
    for n, raw in enumerate(lines):
        line = raw if n in in_run else strip_comment(raw)
        where = f"{name}:{n + 1}"
        if n not in in_run:
            if STATUSES_WRITE.search(line) or WRITE_ALL.search(line):
                problems.append(("statuses", f"{where}: {MSG_STATUSES}"))
            elif bad_line := _check_multiline_permission(lines, n, line.rstrip(), in_run):
                problems.append(("statuses", f"{name}:{bad_line}: {MSG_STATUSES}"))
        if SELF_HOSTED.search(line):
            problems.append(("self-hosted", f"{where}: {MSG_SELF_HOSTED}"))
        if LLM_ACTION.search(line) or LLM_TEXT.search(line):
            problems.append(("llm", f"{where}: {MSG_LLM}"))
        if target and PULL_REQUEST_HEAD.search(line):
            problems.append(("pr-head", f"{where}: {MSG_PR_HEAD}"))
    for start, block_text in blocks:
        for offset in _find_event_expressions(block_text):
            line_no = start + block_text.count("\n", 0, offset) + 1
            problems.append(("event-in-run", f"{name}:{line_no}: {MSG_EVENT_RUN}"))
    problems.extend(check_cache_text(name, lines, in_run, strip_comment))
    return problems


def _iter_strings(obj: object) -> list[str]:
    out: list[str] = []
    stack: list[object] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            out.append(cur)
        elif isinstance(cur, list):
            stack.extend(cur)
        elif isinstance(cur, dict):
            for k, v in cur.items():
                if isinstance(k, str):
                    out.append(k)
                stack.append(v)
    return out


def _yaml_has_target_trigger(doc: dict[object, object]) -> bool:
    for key in ("on", True):
        if key not in doc:
            continue
        val = doc[key]
        if isinstance(val, str) and val in TARGET_TRIGGERS:
            return True
        if isinstance(val, list) and any(x in TARGET_TRIGGERS for x in val):
            return True
        if isinstance(val, dict) and any(t in val for t in TARGET_TRIGGERS):
            return True
    return False


def _yaml_permission_bad(perms: object) -> bool:
    if isinstance(perms, str) and perms.strip() == "write-all":
        return True
    if isinstance(perms, dict):
        statuses = perms.get("statuses")
        return isinstance(statuses, str) and statuses.strip() == "write"
    return False


def _has_valid_timeout(job: dict[object, object]) -> bool:
    if isinstance(job.get("uses"), str):
        return True
    val = job.get("timeout-minutes")
    if isinstance(val, int) and not isinstance(val, bool):
        return val > 0
    return isinstance(val, str) and "${{" in val and "}}" in val


def _check_yaml_job(name: str, job_id: object, job: dict[object, object], problems: list[tuple[str, str]]) -> None:
    if _yaml_permission_bad(job.get("permissions")):
        problems.append(("statuses", f"{name}: {MSG_STATUSES}"))
    if any(SELF_HOSTED.search(s) for s in _iter_strings(job.get("runs-on"))):
        problems.append(("self-hosted", f"{name}: {MSG_SELF_HOSTED}"))
    if not _has_valid_timeout(job):
        problems.append((f"timeout:{job_id}", f"{name}: job `{job_id}`: {MSG_TIMEOUT}"))
    job_uses = job.get("uses")
    if isinstance(job_uses, str) and LLM_ACTION_REF.match(job_uses.strip()):
        problems.append(("llm", f"{name}: {MSG_LLM}"))
    steps = job.get("steps")
    if not isinstance(steps, list):
        return
    for step in steps:
        if not isinstance(step, dict):
            continue
        run_val = step.get("run")
        if isinstance(run_val, str) and _find_event_expressions(run_val):
            problems.append(("event-in-run", f"{name}: {MSG_EVENT_RUN}"))
        uses_val = step.get("uses")
        if isinstance(uses_val, str) and LLM_ACTION_REF.match(uses_val.strip()):
            problems.append(("llm", f"{name}: {MSG_LLM}"))
        check_cache_yaml_step(name, step, problems)


def _check_yaml(name: str, text: str) -> list[tuple[str, str]]:
    if yaml is None:
        return [("yaml-missing", f"{name}:0: PyYAML is required to parse workflow YAML; install PyYAML")]
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return [("yaml-error", f"{name}:0: could not parse workflow YAML: {exc}")]
    if not isinstance(doc, dict):
        return []
    problems: list[tuple[str, str]] = []
    if _yaml_permission_bad(doc.get("permissions")):
        problems.append(("statuses", f"{name}: {MSG_STATUSES}"))
    if any(LLM_TEXT.search(s) for s in _iter_strings(doc)):
        problems.append(("llm", f"{name}: {MSG_LLM}"))
    jobs = doc.get("jobs")
    if isinstance(jobs, dict):
        for job_id, job in jobs.items():
            if isinstance(job, dict):
                _check_yaml_job(name, job_id, job, problems)
    if _yaml_has_target_trigger(doc):
        scope = [doc.get("jobs"), doc.get("env"), doc.get("run-name")]
        if any(PULL_REQUEST_HEAD.search(s) for s in _iter_strings(scope)):
            problems.append(("pr-head", f"{name}: {MSG_PR_HEAD}"))
    return problems


def check_file(name: str, text: str) -> list[str]:
    found = _check_text(name, text)
    seen_tags = {tag for tag, _ in found}
    for tag, msg in _check_yaml(name, text):
        if tag not in seen_tags:
            found.append((tag, msg))
            seen_tags.add(tag)
    return [msg for _, msg in found]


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
