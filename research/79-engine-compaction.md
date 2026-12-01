# 79: Lookback, incremental ranked context compaction in the engine: design, replay rig and measurement plan (#74, #55)

Lookback is the name of the feature; the code lives in `engine/context/`. Status: design and rig written, nothing measured yet. Rates quoted are estimates from earlier measurements and are marked
as such. Prior art and the captured harness requests: research/78-compaction.md (branch `research/compaction`, sections 1,
3a, 4, 6, 9, 10); the cited papers below were read as abstracts there.

## 1. What is decided

The engine keeps the session history itself and compacts it, the same for every harness. Everything runs in
`engine/context/` (pure logic, unit tested, no GPU) and `engine/server/context_hook.*` (the server side). Off unless
`TONA_LOOKBACK=1`; with it off no code path runs and tokens are bit-identical.

| Part | Design |
|---|---|
| Session store | Conversation = system messages plus first message; a request that shares at least half of its history with a stored session continues it (longest common prefix of the message hashes), otherwise a new session. Eight sessions, least recently seen goes first. Messages, sections, summaries and the evergreen list live in RAM only, are never logged and go with the session. Persistence with the stash is not built (a restart loses summaries, the next idle pauses make them again). |
| Sections | A user turn and the agent steps that followed it. A boundary is a user message after a non-user message, and, inside a long agent loop, the assistant message after a tool result once the section holds `TONA_LOOKBACK_STEP_TOKENS` (6000) tokens. A tool call and its results stay in one section. The split of a prefix of the history is the prefix of the split, so a section keeps its identity (hash of its messages) while the history grows. |
| Idle summaries | In a pause the model summarizes the oldest closed section that has no summary: at most 250 words, paths, symbols, commands, errors and decisions verbatim, greedy (reproducible). Once per section, never a summary of summaries. The engine appends the trail itself from the tool calls (files edited and read, commands, error lines), so the artifact trail does not depend on the model. Sections under 300 tokens get the extractive digest, the model adds nothing there. |
| Digest | After each section summary one short idle call merges the summary into a structured overview of the whole session (Intent, Files, Decisions, Next; newer values replace older ones), folded in order, kept in RAM with the session. It enters the context after the evergreen list with its own share of the summary budget (`TONA_LOOKBACK_DIGEST`, 0.25; 0 switches it off), so the history stays covered when the ranked sections cannot hold all of it. |
| Evergreen | Same pass: the model edits a list of goals (2), rules, decisions, open items (`+ kind: text`, `~ E3: text`, `- E3`), capped at 4000 characters, open items and the oldest first out. Never ranked out. |
| Ranking | Eight features, each in [0,1], each with a weight (0 switches it off, which is the ablation): relevance (BM25 of the summary against the last six messages), age (0.5^(sections from the newest / 8)), trending (demand events: later assistant messages that name an anchor of the section, weighted 0.5^(sections since the event / 6), log-scaled; only assistant messages count, so a harness re-injecting files after its own compaction makes no event), importance (content type: user instruction 1.0, decision 0.8, file edit 0.7, fixed error 0.6, read, search or listing 0.2; times 0.7, plus 0.3 of the source: user words 1.0, model text 0.6, tool output 0.5), stale (minus: the share of the files the section read or edited that a later section edits again, or 1 when a later reversal statement names an anchor of the section; the runtime defence for the superseded label), refetch (minus: the share of the section that is output of reads, searches and listings, which the agent can get again), open (plus: an error that no later passing test clears, or an open item that no later section reports done) and an optional 1 to 5 rating that the summarizer writes in the same pass (weight 0 at first). Start weights: 0.30, 0.10, 0.20, 0.25, 0.30, 0.10, 0.15, 0 (hand-set, replaced by the fit below). A section the last compaction kept gets +0.05 (stable head). |
| Selection | Not "best scores until the budget is full": candidates are taken one at a time by score per token (a small section can beat a large one), and the score of a candidate shrinks by `mmr` (0.5) times its largest term overlap with a section already chosen, so two sections that say the same do not both get in. `TONA_LOOKBACK_KNAPSACK=0` and `TONA_LOOKBACK_MMR=0` switch the two off. |
| Compaction | Trigger: estimated prompt above `TONA_LOOKBACK_AT` (0.75) of `n_ctx`. Result: system messages unchanged, one user message (standing context, then the selected summaries oldest first, within 0.20 of `n_ctx` minus the evergreen), an acknowledgement when the next message is a user turn, then the last turns verbatim (up to 0.25 of `n_ctx`, starting at a section boundary, so a call never loses its results). Sections without a summary enter as digest. |
| Stability | The rewritten head is stored in the session (`Frozen`) and put into every later request unchanged while the replaced messages are unchanged (hash check). The next compaction only moves the cut forward and re-selects. If the harness edits an old message the head is dropped and the request goes through as the harness sent it. |
| Recall (return to a topic) | Every request with a frozen head is checked: the sections that were compacted away (and the archive, below) are scored against the current user turn by the share of the idf mass of its terms that their original text contains (stop words dropped, at least two terms, `TONA_LOOKBACK_RECALL_COVER` 0.5). Up to three sections come back as one "recalled context" block between the frozen head and the verbatim tail: the original text if it fits a third of the recall budget (0.10 of `n_ctx`), else the summary. The block only grows until the next compaction, so the tail is prefilled again only when a section is added; the head and its prefix cache stay intact. |
| Archive | The session keeps the original messages of every closed section. When the harness drops or rewrites its own history (its prefix diverges from the stored one), the sections that fell out move to an archive of the session (RAM, 64 MB of text, the lowest score goes first, recalled sections score 1), and stay recallable. With no frozen head the system messages serve as head. |
| Usage | `usage` reports what the model processed (rewritten prompt, cache hits), as it always does. The harness therefore sees a prompt far below its own window, never reaches its own compaction threshold, and keeps its own full history; the engine rewrites each request. `/status` has a `context` block with counters. |

Deviations from the ticket, with the reason:

1. **Sections follow the message structure, not the pause.** A pause is not visible in the history a later request
   brings, and a section must have a stable identity. The pause decides when the model works, not where a section ends.
   Measured on a recorded multi-week agent session (about 27,000 messages): 12,466 pauses between an answer and the
   next event, 8,898 under 3 s, 1,409 of 1 to 10 minutes, 302 over 10 minutes.
2. **Idle threshold 5 s.** `tools/compaction/idle_gaps.py` on that session: a summary job needs about 10 s (2.3 s prefill
   of 3.5K tokens, 400 tokens decode; estimates). Started after 5 s of silence, 81 % of the jobs finish before the next
   request and 0.6 h of GPU time is lost in 862 h of session; after 3 s 73 % and 0.76 h; after 1 s 49 % and 1.4 h.
   Usable idle time after 5 s: 245 h, against a need of about 1,800 jobs x 10 s = 5 h.
3. **A request cancels idle work, it does not park it.** The decode ends at the next token (one pass, about 25 ms). A
   parked job would resume only in the next pause and then redo the prefill; the job is short, and a cancelled section
   comes back in the next pause. The prefill of the job is not interruptible; its prompt is bounded (3.5K tokens,
   `transcript_chars` 12000). Park and resume through the auto-preempt of #44 stays an option if the A/A timing shows the
   cost of lost work or of the prefill.
4. **Scheduling: idle jobs are `Job::idle`**, priority 4 (below warm-ups), taken only while nothing else runs
   (`next_job`), they never preempt (`pick_preempt_victim`) and do not interrupt a warm-up.

## 2. Where the cost goes (estimates, to be measured)

- A compaction changes the prompt from the first byte of the head on. Everything after the system and tools block
  (about 18K tokens, cached) is prefilled again: head 0.20 and tail 0.25 of `n_ctx` give about 58K tokens at 128K, about
  39 s at 1,500 tok/s (prefill rate of research/35). The harness's own compaction costs the summary decode (30 to 115 s)
  plus the head prefill (4 to 26 s). The engine saves the decode and pays the prefill of the tail, so head and tail
  fractions are the main stall lever: 0.15 and 0.10 give about 33K tokens, 22 s.
- Pre-compaction in the pause (built in round 1). When the prompt passes `TONA_LOOKBACK_PRE` (0.65 of `n_ctx`)
  and no summary is missing, the idle worker freezes the compaction for the newest request and computes the rewritten
  prompt with a warm-up job (cached in RAM or on the SSD, interrupted by any request at a slice boundary). The request
  that would cross the trigger then finds its head in the cache and prefills only its new messages. Measured with and
  without (`TONA_LOOKBACK_PREWARM=0`, and `TONA_LOOKBACK_PRE=0` for compaction only at the trigger). Relevance
  uses the turns of that moment, the freshest ones.

## 3. Replay rig

`tona-compact-replay` (`engine/context/tools/`) feeds a recorded session to a variant request by request (every `--stride`
messages) and writes each compaction as a file. `tools/compaction/probes.py` scores the files against the uncompacted
history. Session content stays under `work/` and is never committed; a recorded session is converted by
`tools/compaction/session_to_messages.py` (events to user, assistant and tool messages, thinking, side chains and the
harness's own summaries dropped).

| Variant | What it does | Needs the model |
|---|---|---|
| `engine` | this design; summaries by the model in sequence (the idle worker's prompts and parser) | yes |
| `digest` | the same without model summaries (extractive digests, evergreen empty): what the design gives for free | no |
| `recency` | `engine` with ranking off: newest sections first | yes |
| `harness` | harness-style rolling summary in the shape captured in research/78 section 9: at 0.9 `n_ctx` the model summarizes prior summary plus the old part (tool results clipped to 2,000 characters), last 20K tokens raw | yes |
| `mask` | observation masking: tool results older than the newest ten replaced by a stub until half the window | no |
| `none` | the uncompacted history, where it fits | no |

Probes (recall, from the part of the history that the compaction replaced; items only in the replaced part count):
edited paths, read paths, symbols the model used at least three times, the task goal (first user message), user rules
(messages with never, always, must, use ...), decisions (sentences with chose, instead of, will use ...), the last
error line. A hit is the string in the compacted text; for goal, rules and decisions 60 % of the key terms. Recall that
is only a string match is a lower bound on what the model can use and an upper bound on what it will: the second
measurement asks the model.

Continuity (`tools/compaction/continuity.py`, next step of the rig): the model gets the compacted and the uncompacted
history at the same point (greedy) and the next step is compared: same tool and same target (path or first word of the
command). Needs the model on a server; the uncompacted prompt is up to 128K tokens.

Ground truth (labels). The generator plants facts on purpose, with message positions, in a sidecar
(`synth-small.labels.json`): `keep` (goal, rules, decisions in force, open items, state of an edited file), `fade`
(resolved error, one-off output, dead end), `superseded` (a decision reversed, a value corrected; old and new needle) and
`returns` (a topic mentioned, quiet for many turns, then brought back by a user message; the sidecar lists the request
boundary right after it as a checkpoint). Three tracks per class per session. `probes.py --labels` scores per class on
the events and the checkpoints: keep recall, fade retention (information), superseded recall of the new value,
stale rate (old value present while the new one is missing: counted as an error, worse than a missing fact), returns
recall at the checkpoints; cost is the prompt tokens after the rewrite and the model seconds. `tona-compact-replay
--labels` also emits an event at every checkpoint, for every variant, so recall is compared at the moment of the return.

Synthetic sessions (in the repository, reproducible by anyone): `tools/compaction/synth_session.py` writes a made-up
multi-hour coding session from a seed (all text new): goal first, rules in the second message, tool calls with results
of very different size, files read again, decisions with a reason, errors fixed some turns later, tool pauses mostly
under 3 s and user pauses of minutes with a break of more than ten minutes now and then. `engine/testing/data/compaction/
synth-small.json` (30 turns, 391 messages, 5.5 h, about 30K tokens) is the committed sample; `--turns 400 --seed 2`
makes a long one on demand. `tools/tests/test_compaction_rig.py` checks the generator, the probes and the structure; the
ctest `compact_replay` runs the digest variant on the sample at `n_ctx` 12,000. The recall probes and `continuity.py`
read the same event files, so the comparison runs on the synthetic set in CI (digest, mask, none) and with a model
wherever one is available (engine, harness). Recorded real sessions stay on the machine of their owner as test material.

Fitting the weights (`tools/compaction/fit_weights.py`). `tona-compact-replay --dump-features FILE` writes one line per
candidate at every compaction (its eight features, tokens, whether the selection kept it). The fit is a logistic
regression over the eight features with L2 (eight weights, no more): positives are sections that a later step needs
(labelled sessions: a keep fact, the first mention of a returns fact, the new side of a superseded fact; recorded
sessions, `--proxy`: an assistant message within the next 400 messages names an anchor of the section). Sessions are
split by index, every third one is held out; synthetic sessions of several seeds and windows of the recorded session
go in as separate sets, so no weight is fitted to one session. Reported in this note after the first round: the fitted
weights, held-out AUC and precision of the top third, the AUC with each feature left out, and the end-to-end ablation
(`--weights` with one weight set to 0, probes on the same events: keep, superseded, stale rate, returns).

## 4. Measurement plan (first round)

Scope. Corpus: five windows of the recorded session, each about 500K tokens of history (three to four compactions at 128K),
plus the five captured harness sessions of research/78 section 9 for the request shapes. Variants of section 3 with
`n_ctx` 131,072, overhead 15K tokens (tool descriptions, as measured in the captures). Rounds: three per variant on the
same windows (the model answers are greedy, so rounds measure the server, not the answers; the spread across windows is
the spread that counts). Model: Coder IQ1_M on the PC GPU through the queue, in parts of at most about 20 minutes (one window or
variant per part, resumable from the event files), `TONA_DETERMINISTIC=1`. The recorded session stays on this machine.

Expectation (source) and tolerance:

| Quantity | Expected | Source |
|---|---|---|
| recall, edited paths, `engine` | 0.9 to 1.0 | trail written by the engine, not the model; only sections ranked out lose paths |
| recall, edited paths, `harness` | 0.4 to 0.8 | artifact trail weakest in vendor probes (research/78 section 4: 2.3 to 2.5 of 5) |
| recall, goal and rules, `engine` | at least `harness` | evergreen is never ranked out |
| recall, decisions, `engine` against `harness` | within the spread | summary quality of the same model |
| model time at compaction, `engine` | 0 s (summaries exist) | by construction; idle GPU time instead |
| model time at compaction, `harness` | 30 to 115 s | research/78 section 0 (estimate) |
| prefill after the rewrite, `engine` | 22 to 40 s at 128K | section 2 |
| stall of the request after the threshold, with prewarm | prefill of the new messages only (a few seconds) | warm-up reuses the checkpoint of the head |
| stall of that request without prewarm | 22 to 40 s | section 2 |
| idle GPU time | 5 s per section, about 10 min per hour of agent work | 10 s per job, one section per 3 to 5 minutes (estimate) |
| foreground slowdown A/A | not measurable (below the spread of `ab.py`) | cancel on arrival, bounded prefill |

Tooling: no diagnostics beyond `TONA_DECODE_DIAG`; `/status` `context` block; per-request log lines of the server;
`tools/hw_report.py` and `tools/quiet_check.py` before and after (VM: shared cloud host, noted). A result outside the
expectation is a finding.

Questions and decisions per result: (1) does `engine` match `harness` on recall and continuity within the spread? yes:
tune for stall; no: find the category that loses and fix it first (summary prompt, evergreen rules, budget split).
(2) does ranking beat `recency`? yes: keep, record weights; no: keep recency and drop the ranker code. Per feature: does
removing it lower the labelled recall, raise the stale rate or lower held-out AUC? a feature that changes nothing in
the ablation leaves the code. (3) does the
model summary beat `digest`? no: ship the digest and no idle GPU work at all. (4) A/A: does an idle job slow a
foreground request? yes: interruptible prefill or park. (5) prewarm: is the stall of the first request after the
rewrite below 5 s with it and near the prefill estimate without it? no: look at the cache hit (checkpoint at the end of
the head) before anything else.

Expectation for the labels (first round, synthetic set): keep at least 0.9 for `engine` and below that for `harness`
(estimate: a single summary of 3,000 tokens cannot hold three rules, decisions and open items over 30 turns); stale rate
`engine` near 0 because the latest value sits in the verbatim tail or in a newer summary, `harness` above 0 when the old
value survives in an older summary; returns recall with recall on at least 0.8, with recall off about the keep recall of
the summary only (the planted salt is in the original text, rarely in a 250-word summary); `harness` cannot recall.

## Round 2 (planned): a search tool over the session store

After automatic recall has numbers: a tool the model calls itself ("search earlier context"). Route: a small MCP server
that `tona claude` and `tona opencode` configure, so the harness sees it as an ordinary tool; the engine adding the tool
and answering its calls internally only if MCP is unworkable. Schema under 200 tokens, each result capped at 1 to 2K
tokens: the best sections with their ids. Measured against automatic recall alone: recall per label (the `returns` class
first), tool calls per hour, tokens spent on calls and results, and whether the Coder calls it when it should and leaves
it alone when it should not.

## 5. What is open

- Unit tests and build: the code is written and passes the format, length, complexity and comment gates; the build and
  the unit test `test_context` still wait in the queue behind an exclusive measurement.
- Tuning of the weights, the budget split (head 0.20, tail 0.25) and the step size on the dev windows; the final numbers go
  into this file.
- Embedder relevance (W44, `/v1/embeddings`) against BM25 when it exists.
- Persistence with the stash; the `/v1/messages` compaction block of the
  Anthropic API for harnesses that adopt it (none of the four captured ones calls it).

## Prior art

Closest work and what it says for this design (details in research/78 sections 3a, 4, 10): Measure Before You Manage
(2608.31057, object-aware retention by age and access count on 55 coding trajectories, not significant on the held-out
set) for the demand events and its warning about re-injection; The Complexity Trap (2508.21433) and Hidden Costs of
Forgetting (2610.35496): masking and delayed deletion match summaries on SWE-bench, and under cache-aware pricing no
configuration saves cost, hence the `mask` variant and the prefix stability of the head; What Context Does a Coding
Agent Need (2607.09691): source text beats natural-language summaries, hence the verbatim tail and the engine-written
trail; Beyond Token Savings (2609.32961) and TurnCost (2610.15093): wall time counts, not tokens, hence the stall
measurement; background pre-computation of one summary (research/78 section 3d) is the one-shot cousin of the idle summaries; Generative Agents (2304.03442) for the three-part score; MemGPT (2310.08560) for
the always-resident core memory that the evergreen list copies.
