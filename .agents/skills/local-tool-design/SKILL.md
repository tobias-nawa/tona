---
name: local-tool-design
description: Design and audit tool descriptions, JSON schemas, and system prompts for small and local language models (7B-35B active or dense) in tona-app. Use before adding, editing, or debugging any tool schema or agent system prompt.
---

Read `AGENTS.md` and `docs/contribute/style.md` before changing any system prompt or tool schema. Small local models
(7B-35B dense or MoE) have tighter attention budgets and stricter schema sensitivity than 500B+ cloud models. Design
every prompt and schema for local models first.

## 1. Keep tool count and token budget lean

Every tool schema token sits in the prompt prefix on every turn and competes with user context. On small models, large
tool lists and bloated schemas cause attention dilution, wrong-tool picks, and higher prefill latency
([Less is More, arXiv:2411.15399](https://arxiv.org/abs/2411.15399);
[RAG-MCP, arXiv:2505.03275](https://arxiv.org/abs/2505.03275)).

- Target 10 or fewer tools per focused profile (for example Notes) and keep the full chat toolset under 3,000 schema
  tokens total.
- Cut filler prose from every description. If a parameter name or `enum` already explains the field (`kind`, `sender`,
  `name`, `values`), omit its `description` completely.
- For edit or update tools that mirror a create tool (`update_chart`, `edit_block`), keep identical property names and
  JSON types, but omit repeated descriptions already given on the create tool.

## 2. Separate system prompt from tool descriptions (zero duplication)

Repeating rules across the system prompt and multiple tool descriptions wastes tokens without fixing selection errors
([Looking Is Not Picking, arXiv:2606.16364](https://arxiv.org/abs/2606.16364);
[MCP Tool Descriptions Are Smelly, arXiv:2602.14878](https://arxiv.org/abs/2602.14878)). State each rule once in the
right layer:

| Layer | Owns | Does not own |
|---|---|---|
| System prompt | Role, reply language, date/timezone, honesty and clarification on missing details, unified trust boundary for all tool outputs, privacy rules, canvas vs. chat placement, abstention when no tool is needed | Per-tool parameter lists, enum values, file extension lists, or host UI mechanics |
| Tool description | One crisp sentence stating when to choose this tool (distinct from sibling tools) | Cross-tool trust disclaimers, privacy policies, or approval workflows |
| Parameter schema | Concrete type, enum, and a 2-8 word hint or tiny example only where models mis-type values | Repeated prose from the system prompt or sibling tools |

- State the prompt-injection trust boundary once in the system prompt covering all tool outputs (sources, documents,
  canvas blocks, web snippets, fetched pages). Do not repeat it on individual tools.
- State the language rule clearly and place final-reply language guidance near the end of the system prompt when tools
  return English strings, so multi-turn replies do not drift back to English.

## 3. Describe only what the AI needs to know (hide host internals)

Small models take every sentence in a prompt literally. Mentioning host implementation details causes them to stall,
narrate internal steps, or refuse to call tools.

- Never mention approval cards, confirmation dialogs, undo stacks, canvas versioning, SQLite storage, or whether the
  host asks the user before running a tool.
- Avoid words like "propose", "asks the user first", or "pause for approval" in prompts and schemas. Small models read
  these as instructions to ask in chat instead of calling the tool.
- State the action directly ("Search the web", "Fetch a URL", "Manage reminders and agent jobs"). The host enforces
  approvals, permissions, and undo transparently.

## 4. Keep JSON schemas flat, typed, and unambiguous

Constrained decoders and 7B-35B models fail sharply on polymorphic unions (`oneOf`, `anyOf`, `allOf`), untyped fields,
and schemas nested past 2-3 levels ([JSONSchemaBench, arXiv:2501.10868](https://arxiv.org/abs/2501.10868);
[DeepJSONEval, arXiv:2509.25922](https://arxiv.org/abs/2509.25922);
[Small Language Models for Agentic Systems, arXiv:2510.03847](https://arxiv.org/abs/2510.03847)).

- Give every property an explicit JSON `type` (`string`, `integer`, `number`, `boolean`, `array`, `object`). Never leave
  a property untyped or polymorphic.
- Expose one canonical parameter per concept in the schema. If legacy aliases exist (`for_whom` vs. `kind`, `agent_job`
  vs. `agent`), accept them silently in the Go handler instead of listing duplicates or dead enum values in the schema.
- When a required string field has a non-obvious default for some modes (such as `field` during `mode="search"` in
  `query_documents`), document the exact empty/default value concisely (for example `"" for search`).
- Add a tiny concrete literal only where models fail type shape (for example `[["A","1"]]` for 2D string `rows`,
  `YYYY-MM-DD` for dates).

## 5. Write general principles, never brittle per-tool patches

- Fix failures at the root with general behavioral rules ("ask briefly when a required detail such as location or
  timeframe is missing"; "for 3+ numerical data points or comparisons, add a chart or table to the canvas"). Do not add
  task-specific patches ("for weather forecasts...", "never reply Done.").
- Keep each tool's top-level description narrowly scoped to its own job. Avoid mentioning unrelated nouns (such as
  "audio" in a generic key-points tool) that confuse small models into calling sibling tools
  ([From Docs to Descriptions, arXiv:2602.18914](https://arxiv.org/abs/2602.18914)).

## 6. Preserve KV-cache prefix stability

Prompt prefix caching skips prefill only when the leading token sequence is byte-identical across turns.

- Keep the system prompt and tool array order and bytes identical throughout a session. Never add, remove, or reorder
  tools mid-conversation.
- Inject date only (`YYYY-MM-DD (TZ)`), never time of day (`HH:MM:SS`).
- Put per-request dynamic context (such as the currently open note page) at the very end of the system prompt, after all
  static instructions.

## 7. Verify symmetrically before merging

Every change to `app/internal/agent/` prompts, tool schemas, or `app/internal/documents/query_plan.go` requires:

1. Unit tests: `GOMAXPROCS=2 scripts/go.sh -C app test -race -count=1 ./internal/agent/... ./internal/documents/... ./internal/server/...`.
2. Symmetric local-model evaluation via `bench/agent/app_tools_eval.py` across all supported local models (same cases,
   same date, before vs. after) checking:
   - Total pass rate (`direct_pass` + `followup_pass`) and per-category breakdown.
   - Schema token overhead (`System + tools tokens` and `Tool schema overhead`).
   - False positives, missed tools, wrong tools, bad args, and non-English language retention.
3. Gate check: no hidden characters, no host-internal approval prose, and 100% backwards-compatible tool names and Go
   argument handlers.

## Prior art

- [Less is More: Optimizing Function Calling for LLM Execution on Edge Devices (arXiv:2411.15399)](https://arxiv.org/abs/2411.15399)
- [JSONSchemaBench: A Rigorous Benchmark of Structured Outputs for Language Models (arXiv:2501.10868)](https://arxiv.org/abs/2501.10868)
- [RAG-MCP: Mitigating Prompt Bloat in LLM Tool Selection via Retrieval-Augmented Generation (arXiv:2505.03275)](https://arxiv.org/abs/2505.03275)
- [Small Language Models are the Future of Agentic AI (arXiv:2506.02153)](https://arxiv.org/abs/2506.02153)
- [DeepJSONEval: Benchmarking Complex Nested JSON Data Mining for Large Language Models (arXiv:2509.25922)](https://arxiv.org/abs/2509.25922)
- [Small Language Models for Agentic Systems: A Survey (arXiv:2510.03847)](https://arxiv.org/abs/2510.03847)
- [MCP Tool Descriptions Are Smelly! (arXiv:2602.14878)](https://arxiv.org/abs/2602.14878)
- [From Docs to Descriptions: Smell-Aware Evaluation of MCP Server Descriptions (arXiv:2602.18914)](https://arxiv.org/abs/2602.18914)
- [Looking Is Not Picking: An Attention-Segment Account of Tool-Selection Failures in LLM Agents (arXiv:2606.16364)](https://arxiv.org/abs/2606.16364)

## Maintenance

- Commits end with `Assisted-by: <agent>:<model>` and nothing else about the tool.
- This file is generated from `tools/agent_files/local-tool-design.md` by `tools/gates/agent_files.py`; edit the template,
  not the copies.
