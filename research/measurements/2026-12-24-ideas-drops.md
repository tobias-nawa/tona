# Ideas of #1640 that were dropped after a count or an arithmetic check

Date: 2026-12-24

Decision: none of the items below is built for rc.9. Each row names the cheapest test that decided it and its number.
Items that were built (logprobs, `tona doctor --answers`, context use and speed under each answer, response format keys in
declared order, the `query_documents` tool schema) are in the changelog and have host tests.

## Plan (written before the counts)

- **PROOF:** each idea has a bar that its measured share must reach to be worth code; the bar is written in the table
  before the count was read.
- **NOT BIGGER:** counts over the recorded agent sessions of this machine (10 sessions, 10.5 million tokens of tool
  results) and over six recorded tool-call evaluation runs (3 models, 123 tool calls). No model run, no speed claim.
- **STOP:** one count per idea; stop when the share is far below or far above its bar.
- **Expectation:** the shares below the bars, because the agents of these sessions already avoid repeated reads.

## Result

| Idea | Count | Bar | Decision |
|---|---|---|---|
| Digest instead of the second read of an unchanged file | identical repeat reads are 1.22% of the tool-result tokens | 5% | dropped |
| Parse check and resample of a failing edit | 8 of 491 edit calls fail (1.63%); proxy from a stronger model, so a small model fails more | 3% | dropped |
| Answer receipt (a repeated request answered from the stored one) | exact repeats of the user text are 2.61%, but a whole agent request never repeats (the history only grows) | any whole-request repeat | dropped |
| Hold tool arguments to their schema with the response format mask | see below | 117 of 117 valid calls unchanged | dropped |
| Several candidates of a broken tool call, rollback | arithmetic: decode is bound by the bytes of the experts read per token, so N candidates cost N times; the gain is capped by the failure rate of 6 of 123 (4.9%), of which 4 were the app's own schema (fixed) | gain above cost | dropped |
| Stop when the answer is stable | no signal in the engine today that tells a stable answer from a finished one without a trained probe (see #1643) | none | dropped |

### Tool arguments held to their schema

The 123 recorded tool calls were replayed through the engine's own response format automaton (the code that would be the
mask), once with the keys in sorted order (the engine of rc.9) and once with the keys in declared order.

| | Calls | Accepted | Rejected |
|---|---:|---:|---:|
| Sorted key order | 123 | 89 | 34 |
| Declared key order | 123 | 84 | 39 |

- 3024 of 3024 tool definitions in the recorded requests compile (the tool lists of the app; no other client's list is
  recorded on this machine).
- 6 of the 123 calls break their own schema: 4 are `query_documents` without `field` (the tool schema required a key
  that a list or a search does not use; fixed in the app), 2 are rows of `add_table_block` that are not arrays (Qwen4 and
  Ornith, the XML family). The Inkling calls are all valid.
- The rest of the rejections are valid calls whose keys come in another order than the schema's. The models write the
  keys in their own order in about 30% of the calls, in the declared order and in the sorted order alike.
- An exact mask therefore needs an object mode without key order (a set of seen keys per object frame), about 700 lines
  with the tool-call frame of each family, for the 2 calls (1.6%) that are left after the app fix.

### Found on the way

The automaton wrote the keys of every response format answer in alphabetical order, not in the order of the schema. A
schema with `reasoning` before `answer` made the model answer first. Fixed with a host test that was red before
(`engine/server/tests/schema/test_json_schema_order.cpp`).

## Status of every item of #1640

One line each: built (commit) or not built with its reason and source. Counts of this section were taken on 2026-12-24
over the same 10 recorded sessions (6,996 user turns).

| Item | Status |
|---|---|
| Loop and stall detection, retry from a checkpoint | detection built, `TONA_LOOP_GUARD` (`2026-12-22-loop-guard-offline.md`); the retry is not built: no recorded reply of ours loops, so a retry has nothing to act on in the data |
| Tool calls held to the schema | not built: replay above, 89 of 123 recorded calls pass the mask, 2 left after the app fix |
| Paths limited to existing files | not built: needs the same frame mask; the replay checks argument types, not whether a path exists, so no count exists |
| Edit drafting that resumes after an inserted span | not built: `2026-12-22-history-draft-resume-offline.md` |
| Work in idle time: project digest and warm-up | not built: the summaries of Lookback already use idle time; a digest has no measured error to remove (no count shows a model re-reading for lack of it beyond the 1.22% repeat reads above) |
| Thinking length by difficulty, signal for guessing, injected instructions, draft model for a repository, new model on accepted tasks, steering, adapters, document to adapter, contrastive guidance | not built: each needs a trained probe, a second model or training, see #1643 |
| Candidates with rollback | not built: arithmetic above |
| Parse and resample of a failing edit | not built: 1.63% failing edits |
| Compiler feedback while writing | not built: it runs in the client, the engine has no compiler to call; no count here |
| `logprobs` in the API | built: 513a05a3, streamed in 05d30356 |
| Expert placement from use | already in the engine |
| Early exit | not built: `2026-11-15-self-spec-layer-skip.md` |
| Stop when the answer is stable | not built: no signal in the engine that tells it apart from a finished answer |
| Memory over a day of agent traffic | not measured: the 30-minute soak on the mini model did not finish because the CPU backend needed 100 to 150 s per 117-token prompt on a busy machine (load 47 to 53) |
| Greedy output with and without speculation | not measured as a rate: the golden compare with the MTP and the dflash drafter checks the tokens against the recorded ones (`docs/contribute/verification.md`) |
| `tona doctor` against fixed references | built: 23549bbb (`--answers`, 5 checks) |
| Session state after a restart | already there: SSD checkpoints and the end-of-turn head checkpoint (`2026-12-24-head-checkpoint-rule.md`, `docs/use/environment.md`) |
| Context use, speed, ignored fields | built: 187a2dd2 (context use and speed under each answer); ignored fields were already named by the `X-Tona-Ignored-Fields` header |
| Offline mode the user can verify | not measured fully: a start in a network namespace without an interface made 0 `connect()` calls in 3 minutes; the first chat request did not finish on the busy machine |
| Digest of unchanged files | not built: 1.22% |
| Idle review of a diff, watched folders, quiet and power schedule | not built: no change a count could decide |
| Rules from repeated corrections | not built: 66 of 6,996 user turns look like a correction (0.9%), 0 of them repeat in another session (word overlap 0.5 or more) |
| Continue a cloud session locally | not built: names one client |
| Answer receipt | not built: no whole request repeats |
| 4-bit keys beyond Inkling | not built: no model beyond Inkling offers 4-bit rows (`2026-12-22-kv4-probe-plan.md`) |
| Restore stalls | not measured: needs a first-token timing after a restore on each backend |

## Not tested here, needs a trained probe or a second model (#1643)

Each is one sentence; none can be decided by a count on this machine.

- Signal for guessing (a calibrated probe of the hidden state before the answer): needs a trained probe, see #1643.
- Detection of an injected instruction in a tool result: needs a trained classifier or a second model, see #1643.
- Thinking effort by difficulty: needs a trained difficulty probe, see #1643.
- Steering by a direction in the hidden state: needs a trained vector per behavior, see #1643.
- Adapters per user and an adapter made from a document: need training on the card, see #1643.
- Contrastive guidance of the answer: needs a second forward pass with a second prompt (double decode), see #1643.
- A draft model made from the repository: needs training, see #1643.
- A new model for the tasks that are accepted often: needs a second model, see #1643.

## Other items

- Early exit by layer: measured and dropped on 2026-11-15, see `2026-11-15-self-spec-layer-skip.md`.
- Loop guard (repeated unit ends the answer): already in rc.9 (4,096 tokens of repeats).
- Resume of the history draft: dropped earlier, no new evidence.
- Power and idle review, watched folders: no change that a count could decide; not offered.
- Continue a cloud session: names one client, not an engine feature.
- 4-bit key offset for the KV cache: not offered, no test.
- Expert placement by use: already in the engine.
- Offline mode: started `tona-server` with the mini model in a network namespace without an interface, 3 minutes after
  the first request: 0 `connect()` calls in the system call trace (1 server, 1 run; the answer of the first chat
  request did not finish in that run because the machine was busy, so a request in offline mode stays in the common
  test).

## Test conditions

Counts only, no speed: nothing here depends on the load of the machine.

`python3 tools/hw_report.py` before and after:

- CPU: AMD Ryzen 9 9950X, 16 cores / 32 threads; GPU: AMD Radeon RX 9060 XT (gfx1200), 15.9 GiB VRAM
- RAM: 60.5 GiB; Fedora Linux 44, kernel 7.3.4; hip 7.16
- Load average (1, 5, 15 min): 51.37, 53.82, 39.26; swap in use 6.29 GiB

`python3 tools/quiet_check.py` (2026-12-24 15:08): do not measure (other programs use 52.7% of all CPU threads, the GPU is
97% busy, 14.43 GiB of 15.9 GiB VRAM held by others). The counts above are not affected; no timing is claimed.
