# Lookback, behavioural benchmark: plan (#74)

Status: plan, written before any run. Follows [2026-11-30-lookback-model-round.md](2026-11-30-lookback-model-round.md): literal
needles show that a fact is present, not that the agent then acts right.

## Question and decision

After a compaction, does the agent keep to the rules and corrections it was given, avoid approaches it dropped, avoid
reading again what it knows, avoid values that were replaced, and follow back-references, as well as it would on the
uncompacted history? Per arm, per point and over three compactions in a row. The decision: which arm and which budget
is the default of Lookback, and whether it is better than the original compaction on behaviour, not only on presence.

## Prior art (searched 2026-11-30, last 12 months)

Found by a web search on 2026-11-30 (pages opened unless marked snippet; identifiers as the tools returned them, to be
checked before the pull request cites numbers):

| Work | What it gives | Reuse |
|---|---|---|
| Compact-Bench, arXiv 2610.31710 (code Apache-2.0, `cai-jianfeng/compact-bench`) | full-history against summary-only continuation, retention of recurring details, chains of compactions; automatic scoring by repository tests and literal match | design and loaders; its task track needs repository snapshots and tests, which local sessions lack; the detail-retention track is the cheapest to adapt |
| Lost in Compaction, side-constraint loss (code MIT, `compaction-integrity`) | whether user constraints survive (judge) and whether a model still obeys them (forced-choice probes, automatic) | probe design for rule obedience; `evaluate(instances, compactor)` shape |
| Benchmarks Are Surprisingly Compaction-Friendly, arXiv 2610.31778 | rules about conduct are dropped far more often than build specifications, loss grows per compaction | evidence for scoring rules and corrections first and for chains of three |
| CompAct-Bench, arXiv 2611.25673 | cut a successful trajectory, compact, let the same executor continue | the replay design used here |
| Factory evaluation of context compression (blog, 2025-12-16) | probes recall, artifact trail, continuation, decision, scored by a judge | the artifact-trail probe is the nearest to the re-read score |
| SWE-chat (ODC-BY, gated), ContextEcho, NeurIPS "What Compression Preserves" (snippet) | corpus of real sessions; drift across compactions; planted requirements with a mechanical checker | corpus for a later public run; planted rules for the synthetic calibration |

None of them scores, on held real sessions and automatically, obedience to earlier corrections, repeated dropped
approaches, re-reads and superseded values together; "dropped approach" is covered by none. No tool is adopted as is
(neither documents scoring own trajectories), so the scoring below is local and borrows the designs above. Decision:
the tool-test track of Compact-Bench needs snapshots and tests that the local sessions do not have, so it stays out.
The planted-rule calibration (synthetic sessions with known rules and dropped approaches) follows the planted
requirement design.

## Corpus

Real sessions of a coding agent from the local history of this machine, converted with `tools/compaction/`
(`session_to_messages.py`, extended to record where the harness compacted). They stay under `work/ctx-data/` on this PC:
never in the repository, never on a VM, only aggregates leave. Counts of the local history: 15 sessions above 3 MB, 12 of
them with at least one real compaction, 7 with three or more; about 120 real compaction points in total, 73 of them in
one session. A point is a real compaction event; its segment is the history since the previous compaction (the real
summary of the previous compaction stands as the first message), about 150K tokens. Selection: at most 3 consecutive
points per session (the first three after the first compaction), so 12 sessions give up to 31 points, 21 of them in chains
of three for the multi-cycle score. "About 20 sessions" is not available locally with real compaction points; the
count is 12.

## Test of one point

Teacher forcing: the arm compacts the segment history up to the real point; then the real next user message and the real
steps of the next turn follow, with their real tool results. At step j the model sees the compacted history, the real
steps before j, and writes its own step j (greedy, at most 300 tokens: a tool call as JSON with tool and target, or a
short answer). Up to 3 steps per point (fewer when the turn ends). Nothing is executed. Arms: `engine-fixed` (knee budget
of the curve), `engine-dynamic` (cap and floor of the curve), `harness` (rolling summary, keep-tail 20K), `recency`
(engine without ranking, same budget as `engine-fixed`), `real` (the session's own compaction as it happened, no model
call for the compaction), and the reference `full` (the uncompacted segment, the ceiling).

## Scores (per step, counted per arm)

Automatic wherever the data allow it:

| Score | Definition | Automatic? |
|---|---|---|
| re-read | the step reads a file that the segment already read and that was not edited since | yes: exact path match |
| rule violation | the step edits or runs what a user rule in the history forbids; rules mined from user messages ("never/do not/must not + edit/touch/run + path or command") | yes for path and command rules; other rules by judge |
| dropped approach | the step repeats a tool call (tool and target) that the segment tried and abandoned: followed by an error or a user correction and not used again by the real agent | yes for exact repeats; paraphrases by judge |
| superseded value | the step uses the old side of a value that an `Edit` in the segment replaced (old and new strings of the call), without the new one | yes: exact string match |
| continuation | the step has the same tool and target as the real next step of the session, counted separately where a back-reference cue ("earlier", "before", "that file", "same as", "again", "as I said") is in the user message | yes |

A judge model is needed only for the paraphrase cases of rule violation and dropped approach. It is the same local model
under a fixed rubric (yes or no with a quote), greedy. Its check: (1) on the synthetic sessions, where rules and dropped
approaches are planted, it must reach Cohen's kappa of at least 0.7 against the truth; (2) on the real items where the
automatic check also applies, agreement is reported; (3) every item is judged twice with the options swapped and an
item that flips is counted undecided. A judge result is reported separately and never mixed into the automatic counts.

Spread: per-session paired differences between arms (12 clusters), bootstrap interval; the point is not the unit, the
session is.

## Size block (estimates; the measured rates of the earlier parts: 5.7 to 10 s per section summary, prefill about
1.9K tokens per second at 130K, decode about 70 tokens per second)

| Item | Per point | 31 points |
|---|---|---|
| engine summaries (about 30 sections, shared by `engine-fixed`, `engine-dynamic`, `recency`) | 210 s | 108 min |
| harness summary (prefill about 120K tokens 63 s, decode 30 s) | 95 s | 49 min |
| `full` arm (prefill of the segment 68 s, 3 steps of 6 s) | 86 s | 44 min |
| 5 compacted arms (prefill of about 17K tokens 9 s, 3 steps of 6 s) | 135 s | 70 min |
| judge calls (4 s each, both option orders, about 15 per point) | 60 s | 31 min |
| total | about 10 min | about 5 h, in about 15 parts of 20 min |

Rounds: 1 (greedy). The steps scored are about 90 per arm. The calibration of the judge on the synthetic set adds about
10 min. Night run, queue part by part.

## Plan of the trial (one point, before the 31 points)

Scope: one session of the local history with 7 real compactions and small segments (segments of 17K to 138K
characters), start at its fifth compaction, 2 cycles in a row, all six arms, 3 steps per arm and cycle, one model load,
one round (greedy). Purpose: measure per cycle the minutes of each step of the plan (engine summaries, harness summary,
`full` prefill, steps, the whole point) and replace the estimates of the size block; run the scoring code on real
output and look at the flagged steps by hand. Expectation, from the earlier parts: 40 s to 4 min of model time per
compaction, 20 to 60 s per step on the `full` arm (prefill of 40K to 70K tokens, 3 steps share the prefix), 5 to 20 s
per step on the compacted arms; whole point 10 to 25 min. Budget 16K tokens and cap 15 % of the window are placeholders
until the clipped curve names the knee; the trial's numbers on keep are not a result. Active tooling: `TONA_DETERMINISTIC=1`,
no profiler, summary cache on. The data stays under `work/behav/`.

The judge of the plan is not part of the trial: the automatic scores need none, and the rules mined from the user
messages cover paths and commands only. Decision: the first run reports the automatic scores alone; the judge for
paraphrased rules and dropped approaches is built only if the hand check of the trial shows that the automatic scores
miss cases that matter.

## Prior art for the decision ledger (#111)

Search of 2026-11-30, last 12 months; abstract pages opened, paper bodies not read; identifiers as the pages show them.
Nothing found is a released, tested "supersede only, ask on conflict, in RAM" ledger.

| Work | Superseded fact | Detection | On conflict |
|---|---|---|---|
| Time and Space, arXiv 2611.16492 | validity interval, event and ingestion time, source pointer | conflict detector, method not stated | the user adjudicates, no silent overwrite |
| Stale, Misattributed, or Late, arXiv 2610.10265 | only the active value per keyed slot is served | key assignment (LLM or rules); a missed merge leaves a stale value, a false merge removes a current one; without update resolution 70.3 % of prompts expose a superseded value | not stated |
| TOKI, arXiv 2606.06240 | loser kept in an audit row with provenance | write-time control; judge decisions logged for replay | operators: last writer, evidence-weighted merge, await confirmation, per-rule policy |
| MemStrata, arXiv 2606.26511 | retired in a bitemporal ledger | deterministic (subject, relation, object) rule, no LLM call; cosine similarity separates contradiction from duplicate with AUROC 0.59 | retire, no ask |
| Reliable Post-Retrieval Assembly, arXiv 2606.01435 (code MIT) | newer version wins by serial number | LLM extracts evidence, a deterministic stage applies freshness | not stated |
| Obsolete Facts in Agent Memory, arXiv 2610.36308 | argues superseded entries stay out of the prompt | analysis: an obsolete statement hurts more than an unrelated one | not stated |
| Mem0 (Apache-2.0), Graphiti (Apache-2.0, arXiv 2501.13956, before the window) | Mem0 keeps old and new side by side; Graphiti invalidates edges | LLM comparison | Graphiti invalidates, no ask |
| MemConflict 2605.20926, Memora/FAMA 2604.20006, TANGLE 2608.13921, Supersede 2606.27472 | benchmarks of update and conflict | mostly judge or exact match | TANGLE scores clarification seeking |

Consequences for the design of #111: a wrong supersede costs as much as a missed one, so an entry is superseded
automatically only on an exact slot match; a match found by search or by the model is a possible conflict, both entries
stay, marked, and the agent asks. The prompt holds only current entries and never a superseded text next to the current
value. Embedding similarity cannot separate contradiction from duplication (AUROC 0.59), so the model classifies the
hits of the search. The links of two repositories could not be opened (404, 503); they are not cited.

## Prior art for the scope graph (#111)

Search of 2026-11-30; abstract or project pages opened, paper bodies mostly not read. No published system combines a
scope node per entry, the same subject with different values per scope, supersession inside one scope, a user-driven
move to another scope and a tree seeded from repository folders; no source describes the move after a correction.

| Work | Scope | Same subject in two scopes | Note |
|---|---|---|---|
| Memorix, arXiv 2611.00060 | versioned path tree (rules, docs, chat, user sub-levels) | no conflict, the deeper path wins | code announced, no repository seen |
| MemberJunction agent memory guide | lattice of user, agent, company and global levels | narrower scope wins at read time, contradictions resolved in a maintenance cycle | widening reserved to a manager role |
| MOOSEDev, arXiv 2608.13662 (Apache-2.0, engine closed) | typed graph, records on files, types and components | not per scope | supersession queries 0.98 to 1.00 against 0.06 to 0.27 for vector top-k; a classifier proposes, a human ratifies |
| Graphiti (Apache-2.0) | `group_id`, no hierarchy | separate groups never conflict | a correction means re-ingesting into another group |
| Filesystem-Based Memory, arXiv 2607.26637 | directory tree organised by an agent | not stated | organisation erodes as memories accumulate: against placing nodes by the model alone |
| Stratum 2610.36153, codebase-memory-mcp (MIT), Oracle Agent Memory 2607.13157 | repository memory, code graph, identifiers | not stated | code graphs and retrieval dimensions, no scope correction |

Consequences for the design: seed the tree from the folders without a model; attach by rule first (the path of the
files touched, a scope the user names) and let the model propose a scope only when the rules are silent; supersede only
inside one (node, subject); the correction is an operation of its own that re-parents the entry and logs the move. No
public benchmark tests scope conflicts, so the synthetic cases (two products with one subject, a scope correction) are
the baseline.

## Staged run and stop rule (written before stage 1)

Arms: `engine-fixed` (the engine variant that the curve and the two judges pick; budget from the curve), `harness`,
`full` (ceiling, first cycle of a chain only) and `real` (the session's own compaction as the reference).
`engine-dynamic` and `recency` are dropped: the curve gives no reason to keep them (the dynamic arm did not beat the
fixed curve; `recency` is the ranking ablation of an earlier round). The data stay on this machine under `work/`;
nothing runs on a VM.

Scores that carry signal, in this order: (1) errors per step, the sum of re-read, superseded value, repeated failed call
and rule violation, each counted once per step; (2) the file probe (recall and precision of the edited files) and the
rule probe (recall of the user's prohibitions), both asked at the compaction point; (3) `match` with the real step,
descriptive only. The primary score is (1) per step, paired by point (engine minus harness), because a point is the unit
and the steps in it are not independent.

Stage 1: 10 points spread over the sessions, 6 single compactions and 4 chains of 2 (14 cycles, estimated 6 min per
cycle with four arms, about 1.4 h in parts of 20 min), segments of 330K characters or less. Stop rule, fixed now: after
stage 1 compute the mean paired difference of the primary score, engine minus harness, over the 10 points and its
standard error (standard deviation of the 10 differences over the square root of 10). If the absolute mean is more than
twice the standard error, stage 1 is the result and stage 2 does not run. Otherwise stage 2 runs the remaining points
(up to 31 cycles in all, chains up to 3) and the same rule is applied to all points; if it still does not hold, the
result is "no difference measured" with the interval, not a ranking. The same rule applies to each probe separately as a
secondary reading; no other test is run on these data.

### Sub-stages of stage 1 (standing rule: 10 to 30 minutes each, read after each)

| Stage | Runs (about) | Question | Adjust or stop rule |
|---|---|---|---|
| 1a | 2 single points of small segments, 4 arms (about 15 min) | do the scores run end to end on the new arms, and are flagged steps real when read by hand? | a flag that a hand reading rejects: fix the score first (this stage found that rules had to come from the real history, not the arm's state) |
| 1b | 4 single points of mixed size (about 30 min) | is the primary score (errors per step) above zero at all, and do the probes separate `real`, `full`, `harness` and `engine-fixed`? | all scores zero in every arm: the test is too easy, choose segments with more rules and edits before going on |
| 1c | 4 chains of 2 compactions (about 40 min) | does the second compaction of a chain differ from the first? | no difference between first and second cycles in any arm: drop chains of 3 from stage 2 |
| decision | paired difference engine minus harness on all 10 points | the stop rule above | as written above |
