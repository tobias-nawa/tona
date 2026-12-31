# 78: Context compaction for coding agents, and what the engine can do (issue #55)

Agent research (Sonnet), 2026-11-29. Research only; no engine code, nothing measured here.

Marking per entry:
- **[src]**: source file read on GitHub (commit or release named).
- **[doc]**: vendor documentation page read.
- **[abstract]**: arXiv abstract page read, title and ID verified.
- **[snippet]**: search-result text only, not verified.
- **[code]**: read in our own source or docs.
- **[estimate]**: own reasoning from measured platform rates, not measured for compaction.

Platform rates used for estimates: prefill ~1,500 tok/s (research/35), Coder decode with MTP ~68-74 tok/s on code
(docs/how-it-works.md, 2026-11-20-coder-decode.md), KV about 13.9 KB per token.

---

## 0. Summary

1. **Every harness compacts the same way**: the same model writes a structured summary near 80-90 % of the window; a
   tail of recent messages (about 20K tokens) stays raw. What differs is the cache behaviour: Codex (local path),
   OpenCode and Goose send the whole history plus an appended instruction (prefix-friendly); Aider, Cline (SDK path) and
   Crush build a fresh request (cache-breaking). Claude Code documents "same prefix plus a summary instruction".
2. **Providers now offer server-side compaction** (Anthropic `compact-2026-09-04` and `compact_20260112`, OpenAI
   `context_management.compact_threshold` and `compaction_trigger`). Both return a block the harness must send back
   unchanged. A local server can offer the same contract, but only harnesses that opt in will call it; Claude Code does not
   (client-side), Codex uses its remote path only for OpenAI and Azure Responses providers.
3. **For us a compaction costs two things**: the summary decode (2-8K tokens at ~70 tok/s = 30-115 s, **estimate**) and,
   if the cache misses, a prefill of the whole window (128K = 85 s) plus the head after the swap (4-26 s). The first is
   unavoidable without help; the second is a cache question.
4. **KV eviction is not the answer for us**: general eviction fails on coding agents (PACE, Nexus), and in our hybrid models
   only 12 of 48 (Coder) layers hold a KV, so memory is not the pressure; the DeltaNet state cannot be edited per token.
5. **The 3 best levers** (section 7): (A) make the summarization request and the post-swap head cache hits, (B) speculation
   on the summary decode (history drafts exist; measure acceptance on summaries), (C) a compaction API on our server with
   background pre-computation (hides the decode).

---

## 1. How the harnesses compact today

Rows from source at the named commit unless marked. Subagent reading of raw files (2026-11-29); thread contents of the
issues were not read.

| Harness (version / commit) | Trigger | Summary content | Kept raw | Cap | Summarizer | Prefix reuse | Server endpoint |
|---|---|---|---|---|---|---|---|
| **Claude Code** (docs of 2026-11; our 07 notes: 2.1.309) [doc] | Window boundary of the model; "about 967K" for 1M models; `CLAUDE_CODE_AUTO_COMPACT_WINDOW` (>= 100K), `/autocompact`; reactive on 400 "prompt is too long"; also idle compaction setting | "structured summary" (keeps requests and key code snippets; early detailed instructions may be lost) | CLAUDE.md, auto memory, plan re-injected; up to 5 most recent files re-read (file > 5,000 tokens only as path); skill bodies capped 5,000 each / 25,000 total | docs example: 1,725-token summary | same model | "same prefix plus a summary instruction" (research/07) | none (client side) |
| **Codex CLI** (main 8b2a4a4, rust-v0.172.0) [src] | 90 % of the window (`context_window*9/10`), lower if configured | "CONTEXT CHECKPOINT COMPACTION ... handoff summary for another LLM": progress and decisions; context, constraints, preferences; what remains; critical data and references | recent user messages up to 20,000 tokens, earlier summaries dropped | none found | same model | local path: history plus the prompt as last input; on overflow drops the oldest item "to preserve cache" | remote path (streamed `/responses`, compaction item) only for OpenAI and Azure Responses providers; others use local |
| **OpenCode** (dev 1564bd5, v1.19.6; repo now `anomalyco/opencode`) [src] | `buffer` setting; reserve 15 % (min 16,000 tokens) | template: Objective, Requirements, Decisions, Work State, Next Move, Relevant Files (max 15), Important Context; keep exact paths and error strings | summary plus newest `keep.tokens` | output floor 32,000 tokens; transcript clipped to 2,000 chars per item | optional `compaction` model, else same | whole conversation then the prompt (prefix-friendly); **background pre-compute** (`PRECOMPUTE_LEAD` = 60,000 tokens, default on) writes the summary 30-60 s early and holds it until due | native provider compaction exists for Responses and Anthropic |
| **Cline** (main d92f939, v4.1.28) [src] | 0.9 of usable input (itself 0.9 of the window); target 0.7 | Goal, State (Done/In Progress/Blocked), Highlights, Next, Files (Read/Edited); previous summary merged | 20,000 tokens recent, cut at a tool-pair boundary | 8,192 output | configurable, else active model | SDK path: fresh request with serialized transcript (cache-breaking); docs claim reuse for the older `summarize_task` (not read) | none |
| **Goose** (main c546eaa, v1.61.1; repo now `aaif-goose/goose`) [src] | 0.8 of window, cap 225,000 tokens (`GOOSE_AUTO_COMPACT_THRESHOLD`) | one JSON: user_intent, technical_concepts, files[{path, summary, key_code}], errors_and_fixes, problem_solving, user_messages, pending_tasks, current_work, next_step; rendered as markdown | the summary replaces older messages | none ("as long as the fields need") | same model | in-band hidden user message after the existing conversation (prefix-friendly) | none |
| **Crush** (main 3141f4f, v0.104.0) [src] | window > 200K: 20K tokens left; else 20 % left | Current State, Files and Changes, Technical Context, Strategy, Exact Next Steps | stored as a summary message (cut not read) | none | large model | summary prompt is the system prompt: expected cache break (not confirmed) | none |
| **Aider** (main, 0.86.0) [src] | chat history over `max_chat_history_tokens` (default not verified) | "Briefly summarize", first person "I asked you...", must keep function names, packages, file names, no code blocks | tail of up to half the budget; recursive up to depth 3 | about the budget | weak model first | fresh system prompt plus flat transcript (cache-breaking) | none |
| **Junie** | not documented; closed source [none] | | | | | | |
| **Kilo** | not checked; OpenCode fork, expect OpenCode design | | | | | | |

Trigger range: 80 % (Goose), 85 % (OpenCode), 90 % (Codex, Cline), fixed 20K left (Crush). Our setting: Claude Code
compacts from 128K (`TONA_COMPACT`, docs/use/environment.md [code]).

Failure modes seen in issue titles (threads not read, **[snippet]**): Codex #59807 (active task lost right after
compaction, continuation only acknowledges project rules), Codex #56316 (SessionStart(compact) hook lost on restart),
OpenCode PR #65237 (retry of native compaction after a WebSocket rejection). Design-level risks from source: Aider's
lossy first-person paraphrase and recursion; Crush and Goose have no length cap, so the summary can eat the window;
Cline's SDK path pays full input cost.

Two repositories moved (`sst/opencode` to `anomalyco/opencode`, `block/goose` to `aaif-goose/goose`); research/07 links
may need updating.

---

## 2. API-level compaction

### 2.1 Anthropic [doc, read 2026-11-29]

Two forms, both beta, models from Sonnet 4.6 / Opus 4.6 up.

**On demand** (`anthropic-beta: compact-2026-09-04`, top-level `compaction`):
- Request: the conversation as it stands (same `system` and `tools`), plus `"compaction": {"type": "summarize",
  "instructions": "..."}`. `instructions` (max 16,384 chars) replaces the default prompt completely. Not combinable with
  `context_management`, `stop_sequences`, structured output, `tool_choice` any/tool; last assistant turn must not be an
  open tool call.
- Response: no reply; one `content` block `{"type":"compaction","content":"<summary text>","signature":"..."}`,
  `stop_reason: "compaction"`; `usage.iterations[type=compaction]` carries the tokens. Streaming delivers the block whole.
  Failure: still 200 with empty content and another `stop_reason` (max_tokens, tool_use, refusal).
- Continuation: the block goes first in `messages`, the summarized messages are removed (else 400
  `compaction_block_misplaced`); signature and content must be unchanged (`compaction_signature_invalid`). Turns after the
  block stay verbatim ("keep recent turns"). Compacting again summarizes the old block plus everything after it.
- **Background form**: send the compaction request on a copy of the history, keep working on the full history, swap the
  block in for exactly the messages that were sent when it arrives; "start while the window still has room".
- Not carried: images, documents, fetched URLs inside the summarized range; mid-conversation system messages in the range.
- `cache_control` on the block puts a breakpoint after the summary.

**At a threshold** (`context_management.edits: [{"type":"compact_20260112","trigger":{"type":"input_tokens","value":N}}]`,
beta `compact-2026-01-12`): default trigger 150,000, minimum 50,000. The summary arrives as the first block of the
response; the API drops all earlier blocks; `pause_after_compaction: true` stops after the block so the client can reinsert
recent turns. Compaction runs inside the request that crosses the threshold (no background). Default prompt varies by
model (one documented example asks for a `<summary></summary>` block).

### 2.2 OpenAI Responses [doc, read 2026-11-29]

- Server-side: `context_management` with `compact_threshold` on `POST /responses`; when the rendered tokens cross it the
  server compacts and continues. The stream contains an **encrypted `compaction` item, "opaque and not intended to be
  human-interpretable"**; replay output items in order; items before the latest compaction item may be dropped (not with
  `previous_response_id`). ZDR-friendly with `store=false`.
- Explicit: append `{"type":"compaction_trigger"}` as last input item.
- Stateless `/responses/compact`: send the window, get a new window (encrypted compaction item plus possibly retained
  items); must be passed back unpruned. (Codex source shows no `/responses/compact` URL; research/07 noted removal in
  PR #44273.)
- Tools added with `additional_tools` and `configuration_update` items are carried or re-emitted by the server.

### 2.3 Can our server offer it? (**estimate**, design reasoning)

Tona serves both APIs. The contract is small: accept the parameter, run an internal summarization request over the same
prefix, return one block. Differences that matter:
- The block can be **plain text with an HMAC** (no need for encryption): the Anthropic block is readable text plus
  signature; for the OpenAI item our own `compaction` item type with the text in it is enough because only we read it back.
  A readable block also helps debugging and the quality probes in section 5.
- The summary prompt is ours to tune per model (the largest quality lever the API form gives: Anthropic allows custom
  `instructions`, our default can follow the OpenCode/Goose headings).
- **Adoption is the limit.** Compaction types in harnesses we measured: Claude Code, Cline, Goose, Aider, Crush are client
  side; Codex remote only for OpenAI/Azure providers; OpenCode has native paths per provider package. A request for a
  server-side feature would be used only where a harness already speaks the API to a provider id that matches. Not verified
  that any harness would call it against a custom base URL; this needs a test against each (a stub server that logs the
  request body is enough).
- Overflow already works: our 400 "prompt is too long" wording triggers Claude Code's reactive compaction
  (`engine/server/routes_anthropic.cpp:238` [code]).

---

## 3. Engine-level help: state of the art

### 3a. Cache reuse of the summarization request and of the head

[code] research/35 already covers the mechanism: exact token-prefix match, RAM stash (16 conversations), checkpoints at the
start of the last message, fork and tail; after compaction "the head is only reusable if a checkpoint sits there"; plan C
(checkpoint at the end of system+tools+project block, written to SSD).

New from this research:
- Whether the **summarization request hits** depends on the harness (table above). Prefix-friendly: Claude Code (documented,
  not yet verified on our server), Codex local, OpenCode, Goose. Cache-breaking: Aider, Cline SDK path, Crush (expected).
  For the cache-breaking ones the full window is re-prefilled: 128K = about 85 s (**estimate**, 1,500 tok/s). The engine
  cannot fix a changed prefix, but it can pick the cheapest legal path: when a request shares only the
  tools/system head with a stashed conversation, the fork checkpoint (research/35) saves the head only.
- **Codex "drops the oldest item to preserve cache"** on overflow; OpenCode tunes the reserve from measured p99 step
  growth (22K); both treat the prefix as an asset. TurnCost [abstract, 2610.15093] and The Physical Cost of Context
  [abstract, 2610.34763] argue the same: compaction that rewrites the prefix saves tokens but not executed prefill.
- Beyond Token Savings, arXiv 2609.32961 [abstract]: about 35,000 runs of SWE-bench Verified and Terminal-Bench with open
  weights; policies using about a third of the tokens can take **20-80 % longer** than uncompressed on Terminal-Bench with
  Qwen; token savings are not time savings. Reading: compaction must be priced in wall time including re-prefill.
- CacheWise 2606.16824 [abstract]: vLLM layer on real coding-assistant traces, tool-call-aware eviction, 2-2.6x fewer
  evictions, up to 3.5x faster sessions. Serving-side, same direction as our stash/SSD logic.
- LMCache 2510.09665 [snippet]: truncation can halve prefix hits; non-prefix reuse (CacheBlend) is a separate technique;
  research/35 section 3d already rejects position-independent reuse for DeltaNet for now.

### 3b. Faster summary decode

- A summary copies file paths, identifiers, error strings and user wording from the context, so history-based drafts should
  accept well. We already run history drafts (`engine/server/suffix.*`, SuffixDecoding 2411.04975 [snippet]: up to 5.3x on
  SWE-bench agent workloads, 2.8x over EAGLE-2/3) and MTP on code (96.5 against 41.4 tok/s, decode, [code]).
- vLLM's blog (snippet) says n-gram speculation is effective on summarization sets (up to 2.8x on CNN/DailyMail). **No
  published acceptance numbers on agent-context summaries found**; the rule of thumb in a snippet is that acceptance below
  0.5 is net-negative. Prose in a structured template (headings, bullets) is less code-like than our MTP tuning target, so
  the MTP gain may shrink; the history draft could carry more. This is a hypothesis, not a result.
- Cheap structural levers (no engine change): the summary length. Codex and OpenCode cap or clip; Goose and Crush do not.
  Tokens decoded are the cost: 4K tokens = about 57 s at 70 tok/s (**estimate**).

### 3c. KV-level compression or retention instead of text

| Work | Claim | Evidence for coding agents | Fit for us |
|---|---|---|---|
| PACE, 2611.10240 [abstract], 2026-11-06, one author | plan-aware retention plus bounded positions; 97 % hidden unit tests at 100K vs 42 % (H2O) and 3 % (SnapKV); under 0.7 GB at 1-2M; +9 % wall time | synthetic define-then-use tests, Qwen3-8B and Mistral-7B, one 24 GB GPU; no code link | argues against H2O/SnapKV; the method needs a planner and renumbered positions; not shown on hybrids |
| CodeComp, 2604.10235 [abstract] | code-property-graph priors protect call sites and def-use tokens; matches full-context patch quality, SGLang plugin | bug localization and code generation; no numbers in the abstract | attention layers only; needs a parser in the serving path |
| Nexus Sampling, 2606.23961 [abstract + snippet] | within 1 % of dense on LongBench at 80 % eviction | snippet: SWE-bench 50 tasks at 20 % density: dense 12, SnapKV 8, MorphKV 9, Nexus 8 (tiny sample, check the paper) | best direct hint that generic eviction hurts SWE tasks |
| Practical Online KV Cache Compaction, 2608.00902 [abstract] | immediate compaction hurts; delaying it to use future queries recovers most; eviction more robust than attention matching | BrowseComp-Plus, WideSearch (not coding) | supports "compact late, not eagerly" |
| Attention Matching 2602.16284, KV-Surgeon 2610.25933 [abstract] | up to 50x compaction of KV in seconds, KV-Surgeon +4 QA points at 50x | QA and Long Code Arena, 4B-30B | offline; needs per-head solves; DeltaNet state not covered |
| KVzip 2505.23416, Expected Attention 2510.00636, Cartridges 2506.06266 [snippet] | 3-4x KV, up to 60 % pruned, 38x memory | not agent traces | kvpress is not a deployment engine; Cartridges trains offline (not live) |
| SideQuest 2602.22603 [abstract] | model judges which tokens are still useful; peak tokens -65 % | deep research | trained on 215 samples |

Hybrid-specific: the recurrent state is fixed size (DeltaNet 134 MB per conversation here [code]); only full-attention
layers have a KV, which at our shapes is about 13.9 KB per token, so a 128K window is about 1.8 GB. **Memory is not our
pressure; prefill time and decode time are.** KV eviction would also change the numbers (Rule 3) and a DeltaNet state
cannot be rewound or edited per token, so evicting tokens means recomputing the state from the kept text. I found no
paper that evaluates agent KV eviction on a Qwen3-Next-style hybrid: a gap, not a reason to build.

### 3d. Engine-side background compaction

- OpenCode is the existing proof: pre-compute the summary 30-60 s before it is due (default on), hold it, swap when due.
  Anthropic's background form is the same idea in API shape. No paper found on pre-emptive summarization; 2608.00902 is
  the closest analogue in KV space.
- What the engine knows that a harness does not: idle time (the GPU between user turns), the exact token count, the
  stash state. What it lacks: the right to rewrite the harness's history. So engine-side background work can only
  (1) pre-warm caches the harness will need (research/35 A-C) and (2) serve a compaction API (2.3) so the harness
  receives a ready summary. A summary the engine computed on its own prompt does not match a harness's later request
  token for token, so it cannot be served as a cache hit of that request; it needs the API contract.
- Reuse of the pre-computed summary also requires the swap point to be deterministic: OpenCode records the message count
  at request time and replaces exactly those messages, as the Anthropic doc prescribes.

---

## 4. Quality risks and how they are measured

- **Instructions and paths are what get lost.** Control Under Compression, 2608.01056 [abstract]: compressing the control
  context in 15,525 runs; at 75 % retained 92.7 % vs 93.8 % baseline, at 35 % retained 47.0 % (section-based) down to 19.9 %
  (generic); failures are action-parsing and tool-execution errors. Claude Code's own docs say detailed early instructions
  may be lost and tell users to put persistent rules in CLAUDE.md.
- Factory.ai probe eval (2025-12-16, vendor-run, [snippet]): after compression the agent answers probes on recall,
  artifact trail (files touched), continuity and instruction following over 36,000+ production messages; overall Factory
  3.70, Anthropic 3.44; **artifact trail is weakest for all (about 2.3-2.5 of 5)**. Not independent.
- JetBrains "The Complexity Trap", 2508.21433 [abstract + snippet]: SWE-agent on SWE-bench Verified, five models;
  observation masking and LLM summary both cut cost by more than half, summary not consistently better; observations are
  about 84 % of a turn's tokens; Qwen3-Coder 480B 53.8 % to 54.8 % with masking; a hybrid saves a further 7-11 %.
  Observation masking is a harness lever, but it breaks the prefix unless done at compaction time.
- OpenHands condenser (blog April 2025, [snippet], vendor-run): up to 2x lower per-turn cost at equal performance on a
  SWE-bench Verified subset.
- ACON 2510.00615 [snippet]: learned compression guidelines, peak tokens -26 to -54 %, over 95 % accuracy kept; AppWorld,
  OfficeBench, QA (not coding).
- Measuring on our side: the eval checklist (research/71) applies. Concrete probes for a compaction: (1) file-path recall
  (every path the agent edited appears in the summary), (2) open-task continuity (next action matches the uncompacted run
  at temperature 0 in a fixed trace), (3) instruction survival (a rule given once in turn 3 still holds in turn 40),
  (4) end-to-end: the same SWE task with and without a forced compaction, resolved rate and wall time.

---

## 5. What the engine knows today [code] and what is unknown

| Fact | Source |
|---|---|
| prefill ~1,500 tok/s; head 20K = 13 s; 64K = 43 s | research/35 |
| decode Coder 68-74 tok/s with MTP | docs/how-it-works.md |
| history drafts on all models (8-token suffix match) | docs/how-it-works.md |
| 16 conversation stash, SSD only for start-of-last-message and fork checkpoints | research/35 |
| TONA_COMPACT = 128K default for Claude Code | docs/use/environment.md |
| **Unknown, must be measured first** | |
| prefix hit ratio of a real Claude Code `/compact`, a Codex local and an OpenCode compaction on our server | not measured |
| tokens per pass and decode speed while writing a real 2-8K summary (MTP, history draft, both) | not measured |
| time from compaction swap to first token (head hit or miss) | not measured |
| whether any harness calls a server compaction API against a custom base URL | not tested |

---

## 6. Two proposals of the maintainer: rolling summary and speculative compaction

Both use idle time. Facts that bound them:
- **Idle time is short in agent work.** During an agent loop the GPU is busy decoding or prefilling; real idle windows are
  the human's think and review time between turns (**estimate**, no trace measured). One summary decode is 30-115 s.
- `TONA_PRIORITY` is **not** a scheduler priority today: the engine reads it only on the Mac backend as a RAM reserve
  (docs/use/environment.md [code]). "Work only when the user is idle" would need a new idle definition (no request in
  flight and none for T seconds) and a preemption path; the Stage 2c auto-preempt via stash/SSD and SSE keepalive
  (commit eca4a0ea) is the nearest existing mechanism, not read for this note.
- A background job in its own slot costs a state (149 MB) plus KV (about 13.9 KB per token) per conversation
  (docs/how-it-works.md [code]); `TONA_SEQS` is 2 by default, up to 4. A second slot costs about 0.7 % decode when alone.

### 6.1 Exact compaction requests (needed for 6.2)

| Harness | Request shape | Prompt source |
|---|---|---|
| Codex CLI local path | full history, then the compact prompt as last user input: "You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary for another LLM..." (4 bullets), `codex-rs/prompts/templates/compact/prompt.md` at main 8b2a4a4 | [src], text read by the subagent; my own fetch of the raw file was summarized, not quoted |
| OpenCode | whole conversation, then the summary prompt (headings Objective ... Important Context); transcript items clipped to 2,000 chars, so it is **not** byte-identical history | [src] `packages/core/src/session/compaction.ts`, dev 1564bd5 |
| Goose | in-band hidden user message `compaction_request.md` after the existing conversation | [src] main c546eaa |
| Claude Code | docs: "same prefix plus a summary instruction"; the prompt text is closed source; extracted copies exist (Piebald-AI/claude-code-system-prompts) but were not read; custom text via `/compact <focus>` and a CLAUDE.md "Compact Instructions" section changes the instruction | [doc], prompt not read |
| Cline SDK, Aider, Crush | fresh request, new system prompt or serialized transcript: no matching prefix | [src] |

The instruction varies with the harness version, with user focus text and with config, so a matcher needs a per-harness
table (cheap to keep, but versions change) or must learn the instruction from the first compaction it sees.

### 6.2 Speculative compaction (precompute the exact answer)

Idea: when the context nears a known threshold, decode the answer to "prefix + instruction" in idle time; if the real
request matches token for token, stream the stored answer.

What must hold for a hit, and what usually breaks it:
1. **Same prefix.** The compaction request carries everything up to the moment it is sent. Any turn added after the
   precompute (a tool result is enough) changes the prefix. The precompute can only match a request that arrives at a
   **request boundary**: prompt of request N plus its output, nothing else. A manual `/compact` after the model's last
   answer is such a case; an auto-compact check that runs after tool results are appended is not. Which one the harnesses
   do is **unknown** and decides everything: it needs a trace of real compaction requests (prefix of the compaction request
   against the stored prompt-plus-output of the previous request).
2. **Same instruction** (6.1): varies by version and focus text; OpenCode additionally clips items, Cline/Aider/Crush
   do not share a prefix at all. Candidates with a plausible exact match: Codex local, Goose, Claude Code.
3. **Same sampling parameters and seed**, or accept any valid sample: with temperature above 0 a stored sample is a
   legitimate draw; at greedy it is identical by construction. Thinking models: the stored answer must include or
   replay the thinking the harness asked for.
4. **Known trigger.** Thresholds differ (80, 85, 90 %, fixed 20K left, window settings per user, Claude Code 967K for 1M
   models, our `TONA_COMPACT` 128K). The engine would have to start before every boundary above, say, 70 % of the
   largest known threshold: several wasted decodes per real compaction (**estimate**: one per boundary in the last 20 % of
   the window; at 3-10K new tokens per step that is 2-6 boundaries).
5. **Cost.** Each speculative decode is 30-115 s of GPU in idle time; a wasted one is lost when the user's next request
   arrives (preempt, then the state is restored from the stash). With 2-6 tries per compaction the idle budget needed is
   1-10 minutes of GPU per compaction, against a compaction that happens every 100-300K tokens of work.

Verdict (**estimate**, not measured): **the hit rate is the open question and is probably low for auto-compaction**, since
harnesses compact when the window is crossed, which is usually after a tool result. It is **high for a manual `/compact`**
(no new content between last answer and request) but a manual compaction is rare and the decode could then be hidden more
cheaply by lever 2. Do not build it before the trace. A cheaper form keeps the benefit: pre-warm only the **prefill side**
(plain cache reuse; the stash already holds prompt plus output).

### 6.3 Rolling summary (incremental summary in idle time)

Idea: after every request, in idle time, update `summary_k = f(summary_(k-1), new turns)`; serve it when the harness
compacts, or through the compaction API (2.3).

- **Cost per update**: prompt is `[instruction, summary_(k-1), new turns]`, a different prefix from the main slot, so the new
  turns are prefilled again in the summary slot (delta only: 5-20K tokens = 3-13 s) and the updated summary is decoded
  again (a rewrite of 2-8K tokens = 30-115 s; an append-only delta of 200-500 tokens = 3-7 s). Append-only deltas stay cheap
  but grow without bound and need a periodic full rewrite.
- **Serving**: only through the API (compaction request or `compaction_trigger`), or as a substituted answer to a harness
  request. Substituting an answer to a request whose instruction we cannot see (custom `/compact` focus) is wrong; so is
  answering a request whose structure differs from our headings. Via the API the harness asked for exactly this.
- **Quality**: summaries of summaries are the risk. What I found: Anthropic's own docs support "compact again" (the new
  block summarizes the old one and everything after it); Aider recurses to depth 3 and writes a first-person paraphrase
  without code; Control Under Compression (2608.01056 [abstract]) shows quality falls steeply when the retained share of
  the control context drops (92.7 % to 19.9 % across policies); Factory's probe eval finds the artifact trail (file
  paths) weakest for all methods. **I found no paper that measures drift of repeated summaries on coding trajectories**; the
  known long-dialogue work on recursive summarization (not fetched here) is in dialogue, not code. This is a gap, and
  a measurement of ours (probes of section 4 after 1, 3, 6 recursive updates against one-shot summaries of the full
  history) would be new evidence.
- **Slot and eviction**: a summary slot must not evict the main conversation's checkpoint: slots are limited (2-4), the
  RAM stash has 16 entries and protects recently used ones (research/35). The summary job can run from the stash entry
  of the main conversation (no extra GPU slot while idle) or in `TONA_SEQS`+1 if VRAM allows.
- Prior art: OpenCode precomputes the **full** summary once at a lead of 60K tokens (30-60 s before due) and holds it;
  that is rolling with one update, not many. Anthropic's background compaction is the same one-shot form.

Verdict (**estimate**): one-shot background pre-computation at about 80 % fill (lever 3) captures most of the benefit
of a rolling summary at a fraction of the idle cost and without the recursion risk. A true rolling summary becomes
interesting only if one-shot precompute is too slow for the available idle windows (a 100-second decode against
short idle gaps), and then only append-only deltas with a full rewrite at compaction time.

### 6.4 Comparison with plain cache reuse

| Option | Saves per compaction | Needs | Risk |
|---|---|---|---|
| Plain cache reuse (lever 1) | prefill: head 4-26 s, and up to 85 s at 128K when the request hits the stash | nothing from the harness except a prefix-friendly request | none |
| Speculative compaction (6.2) | prefill and the whole decode (30-115 s) **when it hits** | exact prefix and instruction match at a request boundary; idle GPU | low hit rate for auto-compact (unmeasured); wasted decodes |
| Rolling summary (6.3) | decode, because the summary exists | compaction API or answer substitution; idle GPU; summary slot | drift of recursive summaries; unseen focus instructions |
| One-shot pre-computation via API (lever 3) | decode | harness calls the API | adoption |
| Faster decode (lever 2) | 10-55 s of the decode | measurement | none (greedy-identical) |

Measure before any build: (a) compaction traces of Claude Code, Codex and OpenCode against our server (does the
compaction request equal a stored prompt plus output; what is the instruction text; where does the threshold fall relative
to tool results), (b) real idle-gap distribution between requests in agent sessions, (c) tokens per pass on summaries.

---

## 7. Recommendation: three levers, ranked

| Rank | Lever | Effect per compaction | Quality | Cost | Measure first |
|---|---|---|---|---|---|
| 1 | **Cache-correct compaction** (research/35 plan C and the fork checkpoint; verify that the summarization request of each prefix-friendly harness hits; protect the head checkpoint from eviction) | removes the head re-prefill after the swap: 4-26 s; if the summarization request misses today, removes up to 85 s at 128K (**estimate**) | none (bit-exact) | small (already designed in 35) | log prefix-hit tokens of a real `/compact` in Claude Code, Codex, OpenCode |
| 2 | **Speculation on the summary decode** (history draft acceptance on summaries; MTP scorer on prose; maybe longer draft depth) | summary 2-8K tokens: 30-115 s today; at 1.3-2x (**estimate**, vLLM snippet up to 2.8x) saves 10-55 s | none if greedy-identical (verify pass) | low to medium; mostly measurement and a draft-length tuning | tokens per pass on 10 real summaries |
| 3 | **Compaction API with background pre-computation** (Anthropic `compact-2026-09-04` on demand plus OpenAI `compaction_trigger` item; our own summary prompt; compute when idle after a turn at 80 % fill; hold the result) | hides the whole decode (30-115 s) behind user think time, only if a harness calls it | summary prompt under our control, so measurable | medium (API surface, one block type, tests) | does any harness call it against a custom URL |

Verdicts on the two proposals of the maintainer (section 6): speculative compaction waits for a trace (hit rate unknown,
probably low for auto-compact); a rolling summary is replaced by the one-shot form of lever 3, with append-only deltas
as a later option.

Not now: KV eviction or retention (PACE, CodeComp, KVzip): no evidence on hybrids and on SWE-style tasks, memory is not
the limit, changes numbers; Attention Matching / KV-Surgeon (offline, DeltaNet state not covered); observation masking
inside the engine (harness job; breaks the prefix).

Open points for the maintainer (decision label): whether to ship a compaction API before any harness is known to call it;
the draft-length policy for prose.

---

## 8. Prior art, search

Search: `scan.py arxiv` topic `kv-cache` with `--no-book`, topics v1: windows 2025-11-29 to 2026-06-12 completed, then the run was stopped (later months not covered by the tool, those papers come from web search);
web search and page reads for the rest; GitHub issues were not searched with the tool (no compaction topic exists in
`topics.toml`; a topic `compaction` could be added by the maintainer).

---

## 9. Captured requests (2026-11-29)

Measured, not read from docs. A stub server stands in for the engine and logs every request body; no model and no GPU ran.
The stub is a scripted fake model: it issues planned tool calls inside a throwaway sample project (read, edit, shell,
search), reports a chosen `usage.input_tokens`, and answers a compaction request with a canned summary. Because the model
is scripted, the summary content and the harness retry paths are not exercised; the shape of the requests is.

### 9.1 Setup and limits

| Item | Value |
|---|---|
| Harnesses captured | Claude Code 2.1.332, OpenCode 1.18.35, pi 1.5.0, Junie 26.11.3 (closed source) |
| Environment | the one `tona claude` sets (`engine/client/agent_claude.cpp`); OpenCode, pi and Junie with the provider block that `tona` writes (`agent_opencode.cpp`, `agent_pi.cpp`, `agent_junie.cpp`), context 262,144, output 8,192 (Claude Code, OpenCode) and 16,384 (pi) |
| Scenarios | S1 chat without tools; S2 10 reads, 5 edits, 3 commands; S3 a 90 KB file read twice and a 2.6 KB command output; S4 compaction in the middle of a tool loop (right after a tool result); S5 two compactions in one session; S6 `/compact <focus>`. Each with auto-compact (reported tokens above the threshold) and with a manual `/compact` |
| Not captured (not installed, so no custom-URL test) | Codex CLI, Goose, Crush, Aider, Cline CLI, Kilo, Zed, Continue, OpenHands. Their rows in section 1 stay source reading |
| Rig | `work/w24/` (ignored; README there says how to rerun after a harness update) |

Privacy: the captured bodies hold the system prompt and local paths and stay in `work/w24/`. This section holds structure,
sizes and, for the open-source harnesses, instruction text seen in the captured request (the source file was not read in
this pass). Claude Code is described, not quoted.

### 9.2 Per harness

| | Claude Code 2.1.332 | OpenCode 1.18.35 | pi 1.5.0 | Junie 26.11.3 |
|---|---|---|---|---|
| Request kind | normal streaming `/v1/messages`, not a tool call | normal streaming `/v1/chat/completions`, no tools | normal streaming `/v1/messages`, no tools | **none**: no summarization request of the whole history seen |
| Same prefix as the previous request | **yes**: system, tools and every previous message identical (after dropping `cache_control`); the old last answer plus one instruction block are appended. In a tool loop (S4) the instruction is appended to the same user message as the last tool result | **no**: fresh request, own system prompt, one user message holding a text transcript | **no**: fresh request, own system prompt, one user message holding a text transcript | not applicable |
| Instruction | 6,361 chars manual, 6,912 auto, +56 with focus text; starts with "CRITICAL: Respond with TEXT ONLY. Do NOT call any tools."; asks for an analysis block then a summary block with 9 numbered parts (requests, concepts, files and code, errors, problem solving, all user messages, pending tasks, current work, optional next step); security-relevant user rules must stay verbatim; auto adds one sentence that the request came from the system, not the user; focus text is appended as "Additional Instructions:" | system: "You are a context summarization agent. You are given a conversation between a user and an agent. ..." (630 chars); user message ends with a template (Objective, Important Details, Work State with Completed/Active/Blocked, Next Move, Relevant Files) and rules (keep exact paths, symbols, commands, error strings) | system: "You are a context summarization assistant. ... Do NOT continue the conversation ... ONLY output the structured summary." (310 chars); user message ends with `# Instructions` and a template (Original Request, Progress So Far, Context Needed to Continue) | per step: system "You are a task step summarizer", one user message with observation, action and result, asks for one short sentence; 17 such side requests per 18 steps |
| Sent besides the history | same system, same tool list (the tools are present, calls rejected by the instruction), `max_tokens` 8,192 | no tools, `max_tokens` 8,192; transcript lines `[User]`, `[Assistant tool call]`, `[Tool result]`; each tool result clipped to about 2,000 characters (a 90 KB file became 2,029 characters plus `[truncated]`) | no tools, `max_tokens` 16,384; each tool result clipped to about 2,000 characters (`[... 49275 more characters truncated]`) | n/a |
| Second compaction (S5) | history now starts with the first summary; instruction unchanged | the first summary is passed in `<prior-summary>` with an instruction to merge it; transcript holds only the turns after it | not captured (history of S2 size is below its keep-recent window, see below) | n/a |
| Trigger measured | fired between 250,000 and 252,000 reported tokens at context 262,144 (about context minus 10-12K); 128K `CLAUDE_CODE_AUTO_COMPACT_WINDOW` (what Tona sets) showed no effect against the stub (140,000 and 200,000 did not fire) but works with a realistic request size, see section 9.6 | fired between 252,000 and 254,500: `limit.context - limit.output` = 253,952 | fired between 240,000 and 246,000: `contextWindow - 16,384` = 245,760; needs history above its keep-recent window (about 20K tokens), else the manual command answers "Nothing to compact (session too small)" | no auto trigger seen at 300,000; `/compact` answers "Context will be compressed before the next task" and does nothing at once |
| Next request after the compaction | 2 messages: project memory files and git status as reminders, the summary as a user message, the last answer, **up to 5 recently read or edited files re-injected** as "Called the Read tool ... Result" reminders (a file above 5,000 tokens only as a path note); system and tools identical; in S4 the loop continues with the kept tool call | system and tools identical to the earlier main requests; then a synthetic user turn "What did we do so far?", the summary as assistant message, then either a synthetic "Continue if you have next steps ..." user turn (auto) or the user's next message (manual); in S4 the kept tail of the tool loop follows | system and tools identical; a first user message "The conversation history before this point was compacted into the following summary: <summary>", then the kept raw tail (about the last 20K tokens: tool calls and results unclipped, one result of 52,895 bytes stayed whole) | the next task starts a fresh history: system, a "History processor" message carrying the previous issue and its answer, the new task; no LLM request |

Observed sizes of the compaction request (body bytes): Claude Code S1 70.9 K, S2 78.1-78.8 K, S3 293.7-294.3 K (tool
results are **not** clipped, one result of 103 K characters), S4 75.8 K, S5 second 81.4 K; OpenCode 2.2 K (S1), 7.3-8.3 K
(S2, S4), 8.8 K (S3); pi 3.5 K (S3, clipped transcript). Claude Code's request costs the full window in tokens; OpenCode's
and pi's cost a few thousand.

### 9.3 What changes between scenarios (against S1)

- **Instruction**: identical in all scenarios for each harness. Variants only by trigger (Claude Code auto +1 sentence), by
  focus text (Claude Code +"Additional Instructions"), by prior summary (OpenCode `<prior-summary>`). OpenCode does not take
  a focus: `/compact focus ...` typed in the TUI was sent as an ordinary user message (38 characters), not as a command.
- **Size**: Claude Code grows with the whole history (S3: 4x S2 because large tool results are kept whole); OpenCode and pi
  stay near 3-9 K because of the 2,000-character clip. Clipping is a harness property, not an engine choice.
- **Re-injected files**: Claude Code only (S2: the 5 most recently read or edited files; S3: the large file only as a path
  note). OpenCode and pi re-inject nothing; pi keeps the raw tail instead (S3).
- **Mid-loop (S4)**: Claude Code and OpenCode compact right after a tool result and continue the tool loop with the kept
  tail. The compaction request of Claude Code in that case ends with the last tool result plus the instruction in one user
  message, so the predicted prompt (previous request plus its output) does **not** match: the tool result and its call
  are new content after the stored one.
- **After a user turn (S1, S2, S3 auto)**: Claude Code sends the compaction request before the next user message is sent;
  its history is exactly the previous request, the previous answer and the instruction. This is the request-boundary case
  that section 6.2 needed, and it holds for the manual `/compact` as well.
- **Small histories**: pi and Junie do nothing at S1 and S2 size (pi: below its keep-recent window).

### 9.4 Predictability for the engine

| Harness | Detect | Predict when | Prefix help |
|---|---|---|---|
| Claude Code | last user block starts with "CRITICAL: Respond with TEXT ONLY. Do NOT call any tools." (fixed text over 6 KB; a hash of its first 200 characters is enough); request carries the same tools as the main requests | the harness compares the usage it was told with a threshold of about context minus 10-12K tokens, where context is `CLAUDE_CODE_MAX_CONTEXT_TOKENS` (Tona sets the server context); the engine sees the same number, so it knows one request ahead; `TONA_COMPACT` (`CLAUDE_CODE_AUTO_COMPACT_WINDOW`) moves it: the window minus `CLAUDE_CODE_MAX_OUTPUT_TOKENS` (8,192) is the effective window, and Claude Code compacts about 13K below that (section 9.6) | whole history is a prefix hit if the stash holds the previous prompt plus output; the summary decode is the only cost |
| OpenCode | system message starts "You are a context summarization agent"; no tools | `limit.context - limit.output` (253,952 here); exact | nothing before the instruction; after the swap system and tools (about 18K tokens here) are identical, so only the head hits: the fork checkpoint (research/35) covers it |
| pi | system starts "You are a context summarization assistant"; no tools | `contextWindow - 16,384` (245,760 here), and only when the history exceeds its keep-recent window | same as OpenCode (head about 9K tokens) |
| Junie | per-step summarizer system prompt (side requests, every step); no history compaction seen | n/a | n/a |

The usage the harness reads is what the engine reports, so the engine controls when a harness fires (for example a
`usage.input_tokens` that includes or leaves out cached tokens moves the trigger). Reporting honestly is the rule; the
point is that the trigger is computable from `n_ctx`.

### 9.5 Consequences for the earlier sections

- Section 1 and 6.1 said OpenCode sends "the whole conversation then the prompt (prefix-friendly)". In 1.18.35 the request
  is a fresh one with a summarizer system prompt and a clipped transcript: **cache-breaking**, like pi. Only Claude Code of
  the four captured harnesses keeps the prefix.
- Section 6.2 (speculative compaction): for Claude Code the request is at a request boundary after a user turn (auto and
  manual) and the instruction is fixed, so a stored answer could match; mid-loop (S4) it does not. For OpenCode and pi the
  request cannot match a stored prompt, so only a summary computed by the engine itself and delivered through an API would
  help. Greedy decoding of the stored answer is still identical by construction.
- Lever 1 (cache-correct compaction) matters for Claude Code only; for OpenCode and pi the summarization request is small
  (3-9 K) and the head after the swap is the only reusable part.
- Lever 3 stays an adoption question: none of the four calls a server compaction API against a custom URL (none sent the
  compaction parameter or a `compaction_trigger` item in about 750 captured requests; Claude Code sends only a `clear_thinking` context-management edit).
- `CLAUDE_CODE_AUTO_COMPACT_WINDOW` does work; the earlier "no effect" came from the stub (section 9.6).

### 9.6 Does `TONA_COMPACT` take effect in Claude Code? (2026-11-29, #55)

Yes. Section 9.2 reported "no effect" for `CLAUDE_CODE_AUTO_COMPACT_WINDOW=128k`; that was an artifact of the stub.

**Docs** (Claude Code, model configuration and environment variables). The variable takes a token count of at least
100,000; `k` and `M` suffixes need 2.1.304 or later (2.1.332 here, so `128k` is valid; a bare `200` would mean 200
tokens). It takes precedence over `/autocompact`, `--autocompact` and the `autoCompactWindow` setting, and the window is
capped at the model's context window. `CLAUDE_CODE_MAX_CONTEXT_TOKENS` sets the window Claude Code assumes for a model id
it does not recognize (our id `qwen3.8-flash-next-coder` is not recognized: it applies on its own); for a recognized id it
only applies together with `DISABLE_COMPACT`.

**Cause of the stub result.** `claude --debug-file` prints one line per turn:
`autocompact: tokens=... level=ok|warn|compact effectiveWindow=119808`. `effectiveWindow` = 128,000 - 8,192
(`CLAUDE_CODE_MAX_OUTPUT_TOKENS`), source `env`: the variable was honoured in every stub run. The stub reported
`usage.input_tokens` of 140,000 to 300,000 for a conversation of a few hundred bytes. Claude Code measures the fixed part
(system prompt, tools) as reported tokens minus its own estimate of the messages and logged `fixed prefix ~143168 >
threshold 106808 - compaction cannot help`, then bailed out (`Reactive compact: no assistant messages in summarize set`).
It compacted only when the window itself sat below the reported value (n_ctx 131,072 or 150,000: 3 of 3 runs) or near
n_ctx (the 250K of section 9.2). A faked usage number therefore cannot test the trigger; the request size must grow with it.

**Bisect with the stub** (fake usage 140K, 150K, 200K or 235K on the first answer, then a second turn; 30 runs, 4 of them
compacted: three with n_ctx at or below the reported value, one with the model id `claude-sonnet-4-5`, whose own window
is 200K and which was given 200K):

| Variation | Compaction |
|---|---|
| `128k` or `128000`, n_ctx 262,144 | no |
| window `100000`, n_ctx 262,144 | no |
| without `CLAUDE_CODE_MAX_CONTEXT_TOKENS` / without every other variable `tona claude` sets / `autoCompactWindow` 128000 in settings instead of the variable | no |
| model id `claude-sonnet-4-5` (150K), `claude-sonnet-5`, `claude-stub`, `qwen3-coder`, `stub-model[1m]` | no |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` 131,072 / 150,000 / 200,000 with 128k | yes (reported value above the window) |

None of the variations decides the outcome; the reported number against the real message size does.

**Real-shaped run.** The server code answers `/health` with `n_ctx`, `/v1/models` with the id, `display_name` and `meta.n_ctx`,
and the usage as `input_tokens` = computed, `cache_read_input_tokens` = reused (`engine/server/routes_*.cpp`). The stub was
changed to answer these the same way, with the id `qwen3.8-flash-next-coder`, and to report `usage` = request body bytes / 3.5
split 10 % computed and 90 % cached. The server itself could not run: the CPU build of `tona-server` has no backend (only
`hip-gfx1200`), and GPU jobs were out of scope. Claude Code ran through `tona claude` itself (`TONA_PORT` on the stub, default
`TONA_COMPACT=128k`, real settings written by `engine/client/agent_claude.cpp`), four typed messages of about 92 KB (random
words):

| Request | Reported input tokens | Note |
|---|---|---|
| 1 | 44,781 | first message |
| 2 | 71,137 | |
| 3 | 97,124 | |
| 4 | 99,157 | **compaction request** (347 KB body), debug log levels over the session `ok, ok, warn, compact`, `effectiveWindow=119808`, threshold source `env` |
| 5 | 47,120 | request after the compaction |

The fourth message would have brought the context to about 123K; Claude Code compacted before sending it, at about 97K
reported plus the new message. Without the variable the same conversation would have run on to about 250K (section 9.2).

**What users see.** `TONA_COMPACT=128k` makes Claude Code compact at about 107K tokens of context, not 128K: the window
minus the 8,192 output reserve minus a margin of about 13K that Claude Code keeps. The debug line is the check
(`claude --debug`, `autocompact: ... effectiveWindow=`). No code change is needed.

Rig: `work/w24/` plus the changes of this pass (ignored): stub answers like the server (`REAL_SERVER=1`), reports tokens
from the body size (`TOKENS_FROM_SIZE=1`), `claude --debug-file` for the trigger lines.

---

## 10. Scored rolling memory (prior art, 2026-11-29)

Question: score every piece of session information by importance, recency and frequency of use, and drop or summarize the
low scores first. Marks as at the top; **[meta]** = GitHub API metadata only. A subagent did the reading (page summaries,
not raw text); the OpenHands condenser source and the Letta, Mem0, LangMem and Graphiti code were not opened.

### 10.1 Classic scored memories

| Work | Scored item | Rule | On coding tasks |
|---|---|---|---|
| Generative Agents, 2304.03442 [abstract][src] | each memory | sum of recency, importance, relevance, each min-max scaled to [0,1], weights 1; recency = 0.995 per game hour since last retrieval; importance = LLM rating 1-10 at creation; relevance = embedding cosine to the query | no |
| MemoryBank, 2305.10250 [abstract][src] | each memory | forgetting curve R = e^(-t/S); S starts at 1; each recall adds 1 to S and resets t (simplified, exploratory) | no |
| MemGPT / Letta, 2310.08560 [abstract][src] | no per-item score | FIFO queue; warning at about 70 % of the window so the model can save; at about 100 % evict a fixed share (example 50 %) and write a recursive summary of old summary plus evicted messages; evicted messages stay fetchable | no |
| A-MEM 2502.12110, Mem0 2504.19413, Zep/Graphiti 2501.13956 [abstract] | notes, facts, temporal graph | link or extract and consolidate; no decay score on the abstract pages | no |

### 10.2 Context management for agents, 2025-2026

| Work | What is scored or removed | Evidence on coding |
|---|---|---|
| Anthropic context editing `clear_tool_uses_20250919` [doc] | nothing scored: oldest tool results cleared first above a trigger (default 100K), last 3 pairs protected, `exclude_tools` never cleared | vendor claims only |
| SWE-agent history processors [src] (MIT, 20.9K stars, push 2026-11-23 [meta]) | tags only: last N observations, a re-shown file replaces its earlier view (a crude re-read rule) | SWE-bench |
| Complexity Trap 2508.21433 [abstract] | none; observation masking equals LLM summary in solve rate at about half the cost | SWE-bench Verified |
| Hidden Costs of Forgetting 2610.35496 [abstract] | nothing scored; 42 deletion configs, 9,400 runs; deleting old reasoning is fine if delayed; agents re-fetch deleted content; under cache-aware pricing no configuration saves cost | SWE-bench Verified |
| What Context Does a Coding Agent Need 2607.09691 [abstract] | none; source text beats NL summaries (4/45 vs 27/45), skeletons are no better than deletion; about 9 % of outcomes flip at temperature 0 | SWE-bench Verified |
| SWE-Pruner 2601.16746 [abstract][meta] | lines of a tool output, chosen by a 0.6B model for a goal the agent states; -23 to -54 % tokens (MIT, 319 stars) | SWE-bench Verified |
| Agent-Controlled Forgetting 2610.10590 [abstract] | model picks old tool results, originals archived; about 50 % fewer input tokens, 17 % longer, one case | anecdotal |
| Beyond Compaction (CWL) 2606.11213 [abstract] | typed episodes; keep user turns and active exploration, shed actions already persisted | one 80M-token session |
| Measure Before You Manage 2608.31057 [abstract][src] | objects by age and access count (below) | 55 coding trajectories |
| Selective Forgetting 2608.28978 [abstract][meta] | graph nodes by weighted recency, access frequency, degree centrality and age; prune every 400 turns; -9.8 % nodes, F1 unchanged | LongMemEval, not coding |
| A-MAC 2603.04549 [abstract][meta] | admission by 5 factors (utility, confidence, novelty, recency, type prior; the prior matters most) | LoCoMo, not coding |
| OSL-MR 2606.10616 [abstract] | retention with miss, reacquisition and staleness penalties; beats recency and Generative-Agents baselines | LoCoMo, LongMemEval |
| ACON 2510.00615, AgentFold 2510.24699, AdaCoM 2605.30785, ACM 2607.23809 [abstract] | learned or model-driven compression, no per-item score | not coding, or no numbers |
| OpenCode DCP (dedup of identical calls, purge of errored inputs; AGPL-3.0, 4.5K stars [meta]), pi-context-prune (MIT, 253 stars [meta], self-reported -63 % unopened) | rules, no scores | self-reported |

### 10.3 The closest work: Measure Before You Manage (2608.31057, 2026-08-31)

55 archived coding-agent trajectories. The object-aware policy scores by age and access count (reuse weight
1 + 0.35 * min(k, 5)); baselines FIFO, LRU, uniform compression and a Generative-Agents-style score. Metric: repeated tool
calls (a process measure, not solve rate). Calibration set (15 tasks): 0.30 against 1.93 for FIFO (Holm p = 0.0146);
held-out set (8 tasks): not significant against FIFO (p = 0.5). The paper states that access counts are contaminated:
automatic re-inclusion of an object in the prompt updates its access clock, so LRU collapses towards creation order. It has
no summary baseline and no SWE-bench or Terminal-Bench run.

### 10.4 Attention mass as a frequency signal

H2O 2306.14048 (tokens with the largest accumulated attention), SnapKV 2404.14469 (attention of an observation window at the
end of the prompt), StreamingLLM 2309.17453 (sinks plus window) and MemDecay 2607.10582 (per-region priority and decay,
refreshed on attention, half-lives of 14-189 decode steps, 1.7K-token contexts) all use attention for **KV eviction**. A
rate-distortion position paper (2607.08032 [abstract]) argues that attention and recency fail because they discard before
the next query is known. **No work found that accumulates attention mass over decode steps and maps it to text spans to
choose what a summary keeps.** Attention-guided prompt compression of the LLMLingua kind was not searched separately.

### 10.5 Signals for "frequency of use" in a coding session

| Signal | Available where | Caveat |
|---|---|---|
| File re-reads (the model's own Read of a path it saw before) | harness log and the request history | the harness re-injection after a compaction (Claude Code, section 9) is not a demand event: count only calls the model made |
| Path or symbol mentioned in later assistant text or tool arguments | request history; the engine can match strings in its own stash | needs string matching against stored tool results; false hits on short names |
| Tool result referenced later (a later call uses a value, error string or path from it) | the engine sees both sides | heuristic: n-gram overlap between a later assistant turn and an earlier tool result |
| Edit count and recency of edit of a file | tool calls with a known edit tool name (names differ per harness, section 9) | per-harness name table |
| Attention mass of later decode steps onto an earlier tool result | **engine only**: the harness never sees it | not available in the megakernel path today (the kernel does not export attention weights; cost unmeasured); only the full-attention layers (12 of 48 in Coder) have a KV to read |
| Repeated identical tool calls | request history | this is the failure signal of 2608.31057, not a retention signal |

No paper measures any of these as a retention signal against a summary baseline on SWE-bench or Terminal-Bench (searches:
agent memory importance, recency and frequency eviction; coding-agent context management with tool-result clearing and
observation pruning; accumulated attention for summary selection; GitHub searches for importance, recency, frequency memory
and context-pruning plugins; Terminal-Bench was not searched by name).

### 10.6 Reading for Tona (**estimate**)

1. The score parts exist separately; one use on coding trajectories exists (2608.31057), on few tasks and without a summary
   baseline. A combined importance, recency and frequency score at compaction time is untested on solve rate.
2. The baselines that hold on SWE-bench are simple: observation masking (2508.21433), delayed deletion (2610.35496) and
   line pruning (2601.16746). A scored policy has to beat masking at equal wall time, not tokens (section 3a).
3. Dropping items has a re-fetch cost (2610.35496, 2610.10590: agents re-read what was deleted) and a prefix cost: a policy
   that rewrites the middle of the history misses the cache. In our harness map (section 9) only Claude Code keeps the
   prefix at compaction; OpenCode and pi send a fresh transcript they clip themselves, so an engine-side score would have
   to enter through the API of the compaction (section 2.3) or through an answer the engine writes, not through the history
   the harness holds. The harness owns the history; the engine can only score what it is asked to summarize.
4. The engine's own angle is attention mass per text span, which no paper uses for summaries. A test would need the
   attention weights of the 12 full-attention layers over decode steps, mapped to spans of earlier tool results, then probes
   of section 4 (path recall, task continuity) on a fixed trace with and without the scored selection.
5. A cheap first experiment needs no engine change: on the captured and on recorded real sessions, compute the demand-event
   counts of 10.5 per tool result and check how many later turns depend on results with count 0 (how much a count-based
   drop would have cost).

---

## 11. Prompt shape in batches (#1637)

Cause found in code and reproduced by an offline replay of two captured agent sessions (nine turns each, window 92,901):
the compaction trigger compared the history before masks with 75 % of the window, and the mask window (the last six tool
outputs) moved on every request, so the middle of the prompt changed on each request. The sent prompt stayed below 47K
tokens and most requests recomputed 20K to 36K tokens.

Change: the set of masked messages is session state (by message hash) and is applied identically on each request; new
masks and new compactions start only when the prompt that is really sent passes a threshold (`engine/context/shape.h`).

| Quantity | Formula |
|---|---|
| g | clamp(observed peak growth per request, 1, eff / 4); before any growth was observed the largest message of the tail |
| trigger | eff - g; lowered only by a per-model reliable fill (model data), by the client's own compaction threshold minus g while that client still compacts, or by an explicit setting |
| n (turns per batch) | sqrt(2 m / (w g)), m = mask trigger, w = 0.5 |
| target | max(m - n g, tail share * m) |

A batch recomputes about m tokens and serves n turns (m / n per turn); masked tokens that the model could still use average
n g / 2 over the cycle. Minimizing m / n + w n g / 2 gives n. w below 1 prefers fewer, larger batches; 0.5 gave the fewest
recomputed tokens on the two replays (0.25 gained under 3 % more). Prior art: OpenCode sizes its reserve from measured step
growth (section 1); TokenPilot (arXiv 2606.17016) keeps the prefix stable between batches.

Masking order: stale file contents (a later edit, write, or full read of the same path) first, then other outputs oldest
first, then the current version of each file, then the newest two outputs, then error outputs of the current loop and
re-read pinned outputs. The outputs of the last call are never masked. A masked output names the tool, the path, the size
and how to read it again. A read of a path whose earlier read was masked counts as a re-read; its output is pinned for the
session (fault-driven pinning, Pichay arXiv 2603.09023).

Replay (token counter of 2.8 characters per token, prefix reuse by exact message equality, no model summaries). "After
head checkpoint" is the cost when a changed prompt resumes at the head, as the engine does today after a change in the
middle; "at divergence" is the cost with a checkpoint at the first changed token:

| Session | Version | Requests | Computed, at divergence | Computed, after head checkpoint | Reused share | Largest prompt |
|---|---|---|---|---|---|---|
| Claude Code, 9 turns | before | 30 | 507,895 | 538,416 | 55.3 % | 47,069 |
| Claude Code, 9 turns | after | 30 | 214,030 | 235,490 | 85.2 % | 64,722 |
| pi, 9 turns | before | 46 | 760,695 | 821,956 | 48.4 % | 46,563 |
| pi, 9 turns | after | 46 | 198,372 | 202,904 | 89.9 % | 76,814 |

Client thresholds: at a window of 92,901 Claude Code compacted itself at 69K to 74K reported tokens and pi at 79K to 82K.
The trigger has no fixed share: with the window as the only limit the replays keep the largest prompt at 64.7K (Claude
Code) and 76.8K (pi) of 84.7K. A fixed share only moved the computed tokens by 1 % to 2 % in either direction (shares of
0.70, 0.74 and 0.90 were tried), so the limit comes from the window and the observed growth, and from a model's reliable
fill or a client's own threshold only when those are known.

Compaction inside one turn: a coding agent works 50 to 100 steps on one user message. The newest user message stays
verbatim after the summary, the last steps stay verbatim, call and result pairs stay complete, and the older steps become
a section like any other. The synthetic sessions with one turn of 100 steps at 16K, 32K, 92,901 and 262,144 keep the
prefix stable between events, never exceed the window and reuse 60 % to 87 % of the prompt.

The ledger block stays with the shape: the items of the ledger that the visible history lost (rules, decisions, facts)
are computed at a batch event (a compaction, a client summary, a mask batch) and stored with the session shape. Every
request between two events puts the same block into the same head message, so the head and every token behind it stay as
they were, and the block counts in the prompt size before the thresholds are compared. An item that goes missing between
two events (a section that an idle summary extracted after the compaction) is added at the next event, at most one batch
later; an item stated in the visible history is never missing, because compaction and masking are events. The test with
one turn of 100 steps and decisions that change the ledger between requests showed 9 prefix violations at 16K when the
block was added after `compact()` on every request, and none with the block in the shape.

Where a client compacts: the size that was sent just before the history was replaced by the client's own summary is its
threshold. It is learned once per session (`ShapeState::client_limit`) and the trigger stays one step of growth below it,
so the client never gets there. `tona claude` also sends the window it sets (`X-Tona-Compact`), which holds from the first
request. A per-model reliable fill (`reliable_fill_tokens`) stays unset: the single-question hit rates of Inkling are 86%,
83%, 79% and 85% at 16K, 32K, 48K and 64K, so no fall is visible.

Counting (`/v1/messages/count_tokens`) shows the prompt that the next request would send: a read-only lookup of the
session and a pure `compact()`; no session is created or changed.

Idle summaries and the live conversation: a summary job has a prompt that shares nothing with the conversation. With one
slot it makes the engine stash the conversation (a copy out of the GPU, needed) and, when the next request arrives, its own
state was stashed as well (a second copy and RAM taken from the conversations in use). The engine now forgets the slot of an
idle job at its end. The tokens the next request computes do not change by this (the conversation comes back from the
stash), so it explains time and RAM, not the 70% median after a compaction: a compaction replaces the head of the prompt,
the new prompt shares only the system prompt and tools with the stored one, and that is what is reused.

Message seams come from the chat format (`message_openers`, `answer_opener`, `closing_tokens`). With `<|im_start|>` every
message and the answer open with the same token, so the second-to-last one is the start of the last message. For Inkling
(`<|message_user|>` opens user messages only) and Ministral (`[INST]`) the prompt ends with the last message and the model
writes its own opener, so the last opener is the last message; the old rule put the seam before the last user message, or
nowhere in a loop of tool steps after one user message, and cut the warm-up head before the whole loop.

Last resort: when masks and compaction leave the prompt above the window (one long turn, parallel calls, one result larger
than the window), a model-free ladder runs: mask every older output including the current turn, cut the largest outputs to
head and tail with the way to get them back, reduce the oldest finished steps of the current turn to a digest (every call
and result pair stays), and cut the newest results by what is missing. System messages, the frozen head, and user
messages are never changed, and the newest user message is never summarized. If the system prompt and tools alone exceed
the window, the prompt is left as it is and the server's error stays.

Limit: the cost left is the re-prefill of everything after the first changed message in each batch (about 20K to 26K
tokens per batch in the replays). The numbers come from two captures and an estimated token count; the engine's measured
prefill and the answer quality are not covered.

## 12. Agent-side compaction handled in the engine (#1637)

Measured on a replay of a real Claude Code 2.1.354 `/compact` against Inkling 2 Mini (12 requests, structure only; the
bodies stay out of the repo). Claude Code and pi keep going after their own compaction with a history the engine has never
seen, so everything Lookback knew stayed in the engine and never reached the model again.

| Finding | Consequence in code |
|---|---|
| The compaction request is the running history plus one instruction (about 6 KB) as the last user text; the server merges it into the user's last message when that was a user text | detected by marker and length, split at the marker, taken out of what Lookback observes; the ledger goes in front of it |
| The request after it opens with a summary (14 KB) and the old last answer; the session ID in `metadata.user_id` is unchanged | the same session continues; the guard checks the ledger against the sent prompt verbatim and adds what the summary dropped |
| `metadata.user_id` is a JSON object (device, account, session ID); the tenant hash included all of it, so the ledger endpoint (which sends no body) listed none of those sessions | the JSON is the agent's bookkeeping: its session ID becomes the session key, the tenant is the API key plus a plain user label only |
| First user turns open with `<system-reminder>` blocks (git status, attribution, file notes) | the extractor skips them: in the replay they had become 4 rules and the goal |
| The summary and the instruction contained "Do NOT", "MUST", "use": 9 of 17 ledger items came from the instruction text | summary messages and instructions never reach the extractor |
| pi and OpenCode summarize in a conversation of their own (summarizer system prompt, clipped transcript) | no session, no eviction; the ledger of the matching session is added to its system prompt; pi's kept recent messages find the session after the summary |
| Junie sends a summarizer request per step and no history compaction | side request: never observed |

Decisions: (1) markers sit in one table with agent and version (`engine/context/client_compact.cpp`) and the replaced history
is also found by structure (shorter history, opens with a long user message); a marker only switches Lookback behavior.
(2) The guard block sits at the end of the head (the agent's summary or Lookback's own head): that is the latest position
that stays identical on every later request. A block near the end would move with each request and re-prefill everything
behind it. (3) Rules and decisions are compared and added verbatim with their source turn; a paraphrase counts as missing.
(4) Section summaries are never built from an earlier summary.
