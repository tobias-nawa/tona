# Mac: batched multi-sequence decode rebuilt on main (PR B, #5)

The three Metal commits for batched multi-slot decode (`serial_multi` scheduling and per-slot MTP residual, the
`TONA_METAL_SERIAL_MULTI=auto` default, batched `forward_multi` for Coder, Ornith and Bolt) rebuilt on PR A (`daa184f2`,
which contains main `14c49d81` and later). Speed and bit-identity were measured on the old base
(`2026-11-28-mac-batch-multi.md`, `2026-11-28-mac-multi-decode.md`); this file checks that the port behaves the same.
Shared files that conflicted (`engine/backend/backend.h`, `engine/server/generator.cpp`): main's version kept, the
`serial_multi` field and its read added on top. Decision: the Coder rows are part of the run, because main ships the
Coder on Metal and this change touches the shared batch pass (regression check of a shipped path).

## Plan

### 1. Correctness (by day, Mac)

- **Scope**: `TONA_DETERMINISTIC=1` `tona-check` on mini Ornith and mini Bolt (`--widths 7` with 1 and 2 slots,
  `--prefill 7` with `TONA_PREFILL_CHUNK=64`), then real Ornith and Bolt (`--ref 4 --widths 7` with 1 and 2 slots,
  `--prefill 7`), the Ornith MTP dump; 4-agent server on `mini-ornith` and `mini-mtp` with `TONA_DECODE_DIAG=1`, outputs
  of `TONA_METAL_BATCH_MULTI=0` against `=1`; `ctest -L unit`; all gates on the branch. Expected duration 30 min.
- **Expectation**: 0 rows not bit-identical in every check (as in PR A), outputs of `b0` and `b1` equal under
  `TONA_DETERMINISTIC=1` (source: `2026-11-28-mac-batch-multi.md`, "Bit-exactness and unit tests"), `ctest -L unit` all
  passed (the new test `test_generator_serial` included). Known exception from the old file: with MMA on, real Ornith
  `16K x 2` and `4K x 4` outputs differ at the MMA width boundary; that is a quality question, not a bit-identity one.
- **Active tooling**: `TONA_DETERMINISTIC=1`, `TONA_DECODE_DIAG=1` in the server check only, no profiler.

### 2. Speed A/B (the decision: does batching stay on by default for Ornith, Bolt and the Coder)

- **Scope**: same build, `TONA_METAL_BATCH_MULTI=0` (b0) against `=1` (b1), one server start per point, round 0
  prefill and rounds 1 and 2 decode at depth (3 rounds, 128 tokens): Ornith `16K x 1` (control), `16K x 2`, `4K x 4`;
  Bolt `4K x 1` (b1 control), `4K x 2`, `4K x 4`; Coder IQ1_M with the Q8_0 MTP file `16K x 1` (control), `x 2`,
  `x 4`. 17 server starts, about 40 min. `hw_report` and `quiet_check` before and after; other load logged as sums.
- **Size arithmetic**: Ornith 21.7 GB resident plus KV of 4 slots at 4K or 2 slots at 16K, Bolt 21 GB resident, Coder
  with the SSD arena (`TONA_RAM_GB=19`, `TONA_VRAM_GB=26.8`); all as in the old run, which fit on the 32 GB Mac. Logs
  about 1 MB.
- **Expectation** (source: `2026-11-28-mac-batch-multi.md`, result table on the old base; tolerance 8 percentage points
  on the delta, 3 % on the controls): controls within ±2 % (Ornith) and ±3 % (Coder) with identical text hashes;
  Ornith `16K x 2` +24 %, `4K x 4` +49.5 %; Bolt `4K x 2` +41.7 %, `4K x 4` +62.4 %; Coder `16K x 2` +8.9 %, `x 4`
  +17.1 % (combined decode). A result outside the tolerance is a finding.
- **Active tooling**: `TONA_METAL_BATCH_MULTI` is the only switch; `TONA_DETERMINISTIC` off (production
  numerics); no profiler; `TONA_DESKTOP_GUARD` unset. No build or other GPU job during the run.

## Results

### 1. Correctness (as planned, `TONA_DETERMINISTIC=1`, commit `0406bde4`)

| Check | Result |
|---|---|
| mini Ornith / mini Bolt `--widths 7`, 1 and 2 slots | 0 of 275 and 0 of 538 rows not bit-identical |
| mini `--prefill 7` (`TONA_PREFILL_CHUNK=64`) | ok; max abs nll diff 5.07e-04 (Ornith), 8.45e-05 (Bolt); top-1 equal 48 of 48 |
| real Ornith `--ref 4 --widths 7`, 1 / 2 slots | 0 of 201 / 0 of 404 |
| real Bolt, 1 / 2 slots | 0 of 206 / 0 of 430 |
| Ornith MTP dump (`--mtp embedded --dump`) | byte-identical to PR A |
| 4-agent mini server, 4 prompts, 64 tokens | solo = b0 = b1 for mini Ornith and mini Bolt |
| `ctest -L unit` | 93 of 93 passed (`test_generator_serial` included) |

### 2. Speed A/B (production numerics, 3 rounds: round 0 prefill, rounds 1 and 2 decode at depth)

Combined decode of all agents, tok/s, mean (min to max over the 2 decode rounds):

| Shape | b0 | b1 | Delta | Expectation (tolerance 8 pp) | Text b0 vs b1 |
|---|---|---|---|---|---|
| Ornith 16K x 1 (control) | 30.95 (30.93 to 30.97) | 30.86 (30.81 to 30.91) | -0.3 % | within ±2 %: ok | identical |
| Ornith 16K x 2 | 31.52 (31.49 to 31.56) | 37.80 (37.76 to 37.83) | +19.9 % | +24 %: ok | differs |
| Ornith 4K x 4 | 42.26 (42.20 to 42.32) | 63.37 (63.25 to 63.48) | +50.0 % | +49.5 %: ok | differs |
| Bolt 4K x 2 | 20.54 (20.54 to 20.54) | 29.09 (29.05 to 29.13) | +41.6 % | +41.7 %: ok | identical |
| Bolt 4K x 4 | 20.68 (20.65 to 20.71) | 33.21 (33.10 to 33.33) | +60.6 % | +62.4 %: ok | identical |
| Coder 16K x 1 (control) | 19.93 (19.87 to 19.99) | 20.27 (20.21 to 20.34) | +1.7 % | within ±3 %: ok | identical |
| Coder 16K x 2 | 17.67 (17.62 to 17.72) | 18.08 (17.87 to 18.29) | +2.3 % | +8.9 %: 6.6 pp lower, inside the tolerance | identical |
| Coder 16K x 4 | 11.09 (11.04 to 11.13) | 12.46 (12.15 to 12.78) | +12.4 % | +17.1 %: 4.7 pp lower, inside the tolerance | identical |

Findings:

- Only 2 decode rounds per point (the third round reuses the prompt and measures decode; the spread is the min to
  max of these 2 rounds, not a confidence interval).
- Ornith `16K x 2` and `4K x 4` text differs between b0 and b1 with production numerics; the plan named this as the
  known MMA-boundary effect of the old file. The mean tokens per pass differs too (`4K x 4`: 1.98 b0, 1.50 b1), so the
  drafts are accepted less often under b1 and the gain is net of that. Under `TONA_DETERMINISTIC=1` the outputs are
  equal (section 1). Checked on the real server under `TONA_DETERMINISTIC=1` (section 3): identical.
- Coder gains are smaller than in the old run (+2.3 % against +8.9 % at `x 2`), the old run had a wide spread
  (18.17 to 20.07) so its mean was uncertain.

Decision: batched decode stays on by default for Ornith, Bolt and the Coder, because every shape is at least as fast
as b0 (controls unchanged, Bolt +42 % and +61 %, Ornith +20 % and +50 %, Coder +2 % and +12 %), the Coder text is
identical, and the checks of section 1 are bit-exact.

### 3. Follow-up: why Ornith tokens per pass fall at 4K x 4 (coordinator's question)

Plan: (a) real Ornith server under `TONA_DETERMINISTIC=1`, `4K x 4` and `16K x 2`, b0 against b1, 2 rounds (round 1
at depth), 128 tokens, text hashes and tokens per pass (4 server starts, about 6 min, no build during the run);
(b) per-slot tokens per pass of the production run. Expectation: if only rounding, text and tokens per pass equal in
(a); if scheduling, tokens per pass differs in (a) too.

| Run (deterministic) | b0 tok/pass | b1 tok/pass | Text hashes b0 vs b1 | Combined decode b0, b1 (tok/s) |
|---|---|---|---|---|
| Ornith 4K x 4 | 1.99 | 1.46 | all 4 identical | 43.01, 55.90 |
| Ornith 16K x 2 | 1.92 | 1.90 | both identical | 32.33, 37.00 |

Per slot, production numerics, `4K x 4`, round 1 (from `ornith-4096x4-b*.log`): b0 2.15, 2.03, 1.88, 1.87; b1 1.59,
1.51, 1.42, 1.49. All four slots lose, and in three of four slots the text is identical between b0 and b1 (only the
slot with the 3457-token prompt differs).

Finding: the drop is not rounding and not a wrongly fed draft state. It appears with equal text under
`TONA_DETERMINISTIC=1`, in every slot. Cause is the budget of the batched pass: it holds at most `BMAX = 8` tokens
across all slots. `Generator::allocate` shares them by expected acceptance and the cost table (`PassCosts::multi`; the
Metal table is the single-slot pass cost), and `cap = BMAX / slots` trims only fixed blocks (history, thinking close,
probe) to their equal share (`generator.cpp`, `share = go.size() > 1 && !serial_multi_`). At 4 slots the pass has 8
tokens, 2 per slot, one draft each; with 2 slots the budget is 4 per slot and tokens per pass is unchanged (1.92 against
1.90). The serial path plans each slot up to the full width on its own and pays one pass per slot. The +50 % is
therefore net of the shared budget; whether a different allocation gains more is the question of #165.

The text difference of production numerics (`16K x 2`, `4K x 4`: one slot) is the verify pass at another batch width
taking another float path at a near tie; under `TONA_DETERMINISTIC=1` it is gone. The rule-3 teacher-forced Delta NLL
is not run: the deterministic outputs are equal and the production difference is one slot in two shapes of the same
class as the existing width-boundary effect of `forward` at other widths.

Decision: no Ornith quality gate is added, because the outputs are bit-identical under `TONA_DETERMINISTIC=1` in both
shapes and the production difference is a verify-width rounding, not a state error.

Decision: the allocation stays as it is in this PR, because changing the draft planning alters acceptance and needs its
own plan and measurement (#165).

### Test conditions

Speed run, 2026-12-01 04:34 to 05:23, commit `0406bde4` (worktree of PR B, dirty only by this file); `hw_report` and
`quiet_check` before and after are in `2026-11-30-mac-batch-multi-port-logs/cond-before.txt` and `cond-after.txt`.
Quiet check before: warning, other programs 6.8 % of all CPU threads (load 1.66). After: warning, load 2.61 (lags,
other programs 3.6 %). No foreign load stayed that could be quieted, so the run was measured as is. Runs:
`runs.jsonl`, `driver.log`.
