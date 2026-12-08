---
name: agent-files
description: Author, review, or update AGENTS.md files and Agent Skills (tools/agent_files/) within Tona's context budgets and cross-agent sync rules. Use before creating or editing any AGENTS.md, CLAUDE.md, GEMINI.md, or SKILL.md.
---

Read `AGENTS.md`, `docs/contribute/style.md`, and `research/43-agent-harnesses.md` before changing any agent instruction
file or skill. Agent instruction files are maintainer-owned (`CODEOWNERS`, `tools/gates/agent_config.py`); outside
contributors describe requested changes in an issue instead.

## 1. Hard byte-size budgets

Enforced automatically by `tools/gates/agent_files.py --check`:

| Scope | Hard cap | Why |
|---|---|---|
| Root `AGENTS.md` | `<= 16 KiB` (aim `<= 12 KiB`, ~150 lines) | Stays below Antigravity/Windsurf rule limits and Claude Code's 200-line guidance |
| Root + any nested `AGENTS.md` chain | `<= 28 KiB` | Stays below OpenAI Codex's 32 KiB `project_doc_max_bytes` silent truncation ceiling |
| Any skill (`tools/agent_files/*.md`) | `<= 12 KiB` (aim `<= 8 KiB`) | Prevents context bloat when loaded on demand |

## 2. Acid test and progressive disclosure

Bloated context files increase inference cost by over 20% without improving task success
([Evaluating AGENTS.md, arXiv:2602.11988](https://arxiv.org/abs/2602.11988)), and stale instructions override live code
90.1% of the time ([Stale Instruction Files Override the Code, arXiv:2610.30571](https://arxiv.org/abs/2610.30571)).

- **Include only what passes all three checks:** needed in most sessions, not discoverable from reading the code, and
  not already enforced automatically by a hook or CI gate (zero lint leakage).
- **Use progressive disclosure:** keep root `AGENTS.md` as a short contract and router. Put long tables, opt-in flags,
  checklists, and templates in `docs/` and load them on demand.
- **Keep volatile facts out of `AGENTS.md`:** never embed per-model tok/s benchmarks, experiment commit hashes, or
  fast-moving internal header lists in instruction files (benchmarks belong in `BENCHMARKS.md`; details in `docs/`).
- **Write direct imperatives:** prefer concrete commands and constraints over conditional prose, and preserve the
  code-wins clause so live code and gates override stale text.

## 3. Cross-agent sync and stub rules

- **Single source of truth:** author every skill in `tools/agent_files/<name>.md` with YAML frontmatter (`name` and a
  trigger-rich `description`), add `<name>` to `SKILLS` in `tools/gates/agent_files.py`, and run
  `python3 tools/gates/agent_files.py` to generate `.agents/skills/`, `.claude/skills/`, and `.github/skills/` copies
  plus `CLAUDE.md` and `GEMINI.md` `@AGENTS.md` imports. Never hand-edit generated copies or use symlinks.
- **No shadowing stubs:** do not add `.github/copilot-instructions.md`, `WARP.md`, or `.cursor/rules` pointer stubs;
  Copilot reads `AGENTS.md` natively, and a `.github/copilot-instructions.md` stub shadows `AGENTS.md` in Zed
  (`research/43-agent-harnesses.md`).
- **Keep links and anchors valid:** preserve headings referenced by other docs (`tools/gates/md_links.py`), and keep
  root `AGENTS.md`'s skill and directory lists in sync with the tree.

## 4. Verification before committing

1. Run `python3 tools/gates/agent_files.py --check`.
2. Run `python3 tools/gates/hidden_chars.py`, `python3 tools/gates/md_links.py`, and `python3 tools/gates/english.py`.
3. Run `work/venv-test/bin/pytest tools/tests/test_gates_agent_files.py tools/tests/test_gates_hidden_chars.py`.
4. Check `docs/contribute/style.md`: plain US English, zero em dashes, `91.1%` without space, no AI slop.
5. Commits end with `Assisted-by: <agent>:<model>` and nothing else about the tool.

This file is generated from `tools/agent_files/agent-files.md` by `tools/gates/agent_files.py`; edit the template, not
the copies.
