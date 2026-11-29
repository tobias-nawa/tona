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
