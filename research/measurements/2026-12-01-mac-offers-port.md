# Mac: installer offers and M1 Max anchors for Ornith and Bolt on the A to D branch (PR E, #7)

The installer offers Ornith (coding alternative) and Bolt (knowledge) on the Mac classes and estimates their speed from
anchors for the M1 Max 32 GB (`installer/modules/metal_apple.cpp`): Ornith 33.7 tok/s decode with the embedded MTP at
16K and 370.9 tok/s prefill at 15K, Bolt 17.9 tok/s decode at 16K and 156.3 tok/s prefill at 15K. The anchors were
measured on the Metal backend of PR A before the batched decode (PR B), the LiLiCorr drafter (PR C), and the rollback
and grouping changes (PR D). An installer must quote what a user gets, so this file checks that the anchors still hold
on the branch the offers are merged on, and changes them where they do not.

## Plan

### 1. Installer checks

- **Scope**: build the branch, run the installer unit tests (`test_mac`, `test_flow`, `test_tui`, and the other
  installer tests of `ctest -L unit`), validate `data/modeldb/offer.json` against its schema through the tests.
  Expected duration 15 min (build included).
- **Expectation**: all tests pass; the offer data has the two Mac classes with Ornith as the coding alternative and Bolt
  for knowledge, next to the PC entries of main (the merge of `offer.json` keeps both).

### 2. Anchors on the merged branch (the decision: do the quoted numbers stay)

- **Scope**: one server start per run, 1 agent, context 16K, prompt just under the context from the code corpus, round 0
  prefill and rounds 1 to 4 decode (128 tokens, prompt reused), method `scripts/bench-anchors.py` of the earlier anchor
  runs, `ornith-1.5-35b-a3b` Q4_K_M (embedded MTP on) and `nemotron-bolt-74b-a9b-24gb` (no drafter), builds of PR A
  (before B), of PR B (A plus batched decode) and of PR D (A to D, the stack a user gets when all merge), 2 starts per
  point: 3 builds x 2 models x 2 starts = 12 starts, about 35 min. PR C is not a separate build: its drafter is opt-in
  (`--dflash`) and does not change the default path.
- **Size arithmetic**: the decision is whether four numbers move by more than their tolerance; 2 starts with 4 decode
  rounds each give 8 decode samples per point and a spread of 0.1 to 0.6 % (PR B to D runs), small against the 5 %
  tolerance. Larger sizes (3 starts, 64K) would not change the decision.
- **Expectation** (source: the anchors above, the single-slot path of PR B is the unchanged `run()` path, PR D reported
  +2 to +3 %): Ornith decode 33.7 (A), within ±2 % on B, +0 to +3 % on D; prefill 370.9 within ±3 %; Bolt decode 17.9
  and prefill 156.3 on the same terms. Tolerance for keeping an anchor: ±5 % on the A build, since the anchors came
  from older runs of the same code. A number outside is a finding.
- **Active tooling**: `ab_load.LoadLog` at every start (process lists stripped), default environment (`TONA_SEQS=1`),
  no profiler, no drafter file for Bolt. No build or other GPU job during the run.

## Results

### 1. Installer checks

The installer tests (12 of 12 in `work/build/installer-test`, among them `test_mac`, `test_flow`, `test_tui`,
`test_offer_catalog`) and the `offer` test of the engine build pass. `offer.json` has the Mac knowledge entries
(`mac-32gb`, `mac-64gb`) and the Ornith alternative for coding next to main's PC entries. As planned.

### 2. Anchors on the merged branch (1 agent, 16K, 15,179-token prompt, 2 starts x 4 decode rounds = 8 samples)

| Model, build | Decode median (min to max), tok/s | Prefill, start 1 / start 2 (tok/s) | Tokens/pass |
|---|---|---|---|
| Ornith, PR A | 30.84 (30.73 to 30.95) | 308.0 / 359.8 | 1.78 |
| Ornith, PR B (A + batched decode) | 30.76 (30.66 to 30.85) | 309.0 / 361.0 | 1.78 |
| Ornith, PR D (A to D) | 31.66 (31.51 to 31.74) | 311.9 / 364.2 | 1.78 |
| Ornith, build of the old base (28 Nov) | 30.76 (30.70 to 31.04) | not read | 1.78 |
| Bolt, PR A | 17.91 (17.87 to 18.03) | 144.0 / 155.1 | 1.00 |
| Bolt, PR B | 17.93 (17.87 to 18.05) | 144.5 / 155.1 | 1.00 |
| Bolt, PR D | 18.24 (18.19 to 18.31) | 145.7 / 156.6 | 1.00 |

Read against the plan (anchors: Ornith 33.7 decode, 370.9 prefill; Bolt 17.9, 156.3; keep within 5 % on the A build):

- Bolt: decode 17.91 (+0.1 %) and prefill 155.1 (second start, -0.8 %; the first start is a cold start after another
  model): both anchors hold. B changes nothing for one agent (17.93), as expected; D adds +1.8 %.
- Ornith prefill: 359.8 (-3.0 %) holds. B changes nothing, D +1.3 %.
- **Finding: Ornith decode on the A build is 30.84 tok/s, 8.5 % below the anchor 33.7**, outside the tolerance. The
  tokens per pass are 1.78, the anchor run had 2.01 to 2.07 on the same prompt size. The build of the old base gives
  the same 30.76 and 1.78 today, so the difference is not the merge with main, not B, and not machine drift of one
  build; the anchor of the earlier file is not reproduced by the code that produced it. Cause not found (the earlier
  run's prompt is not kept apart from the corpus; the acceptance of the embedded MTP depends on the text).
- B (batched decode) leaves the single-agent rate unchanged (30.76 against 30.84, Bolt 17.93 against 17.91): the
  anchors do not depend on whether B merges.

Decision: the Ornith decode anchor becomes 30.8 tok/s (measured on the A and B branch, 8 samples, spread 0.7 %),
because an installer quotes what the code gives today and the old value is not reproduced; the prefill anchors of both
models and the Bolt decode anchor stay (within 3 %). The KV slope of Ornith (3.5K to 15K) is not measured again;
the context scaling of the estimate keeps its fit, noted in the code comment.

Decision: the anchors are not raised to the PR D values (Ornith 31.7, Bolt 18.2), because D is a separate PR and the
anchor must hold for the branch without it; if D merges, the difference (+1.8 to +2.6 %) stays inside the range the
estimate gives (plus or minus 15 %).

### Test conditions

Anchor runs 2026-12-01 06:05 to 06:25 (old-base run 06:30), PR E worktree (commit `7f2ee88d` plus the anchor change),
`hw_report` and `quiet_check` before and after in `2026-12-01-mac-offers-port-logs/cond-before.txt` and
`cond-after.txt`. Quiet check before: warning (other programs 18.0 % of all CPU threads, load 14.8 from the builds
just before, the GPU 5 % busy); after: ok (load 1.22). The first runs (PR A build) started under that load; the
second start of each point and the later builds ran with the load down, and the A and B results agree within 0.3 %, so
the load did not move the numbers. Measured as found.

## Follow-up: why the Ornith decode anchor is 30.8 and not 33.7

Plan (written before the run). The earlier run of 33.7 tok/s (2.01 to 2.07 tokens per pass) used the same corpus, the
same prompt text (`HEAD` plus a corpus slice just under the context) and the same prompt size of 15,179 tokens, and the
corpus file is unchanged since 2026-11-12. Two settings differ from the anchor run of this file: it ran with
`TONA_DETERMINISTIC=1` (half-MMA off, exact verify numerics) and decoded 256 tokens per request, this file's run with
production numerics and 128 tokens.

- **Scope**: build of PR A, `ornith-1.5-35b-a3b`, 1 agent, 16K, 1 start, 5 rounds (round 0 prefill, 4 decode); 4 arms:
  `TONA_DETERMINISTIC` 0 and 1, each with 128 and 256 tokens per request. Then one server start that writes the prompt of
  the point to `work/corpus/` and prints its sha. 5 starts, about 12 min.
- **Size arithmetic**: the question is which of two settings moves tokens per pass by 0.25; a 2 x 2 design with 4
  decode rounds per cell (spread below 1 % in the runs above) separates them; more cells or starts would not change the
  attribution.
- **Expectation** (hypothesis): the deterministic arm with 256 tokens reproduces about 2.0 tokens per pass and 33 tok/s;
  production numerics with 128 tokens give 1.78 and 30.8 (measured above). Either the numerics or the length carries the
  difference; both would show as a split of the 4 cells. A cell outside this is a finding.
- **Active tooling**: `TONA_DETERMINISTIC` as named, no other variable, no profiler; no build or other GPU job during
  the run.

### Result of the follow-up (2026-12-01 06:34 to 06:39, build of PR A, 1 start per cell, 4 decode rounds)

| `TONA_DETERMINISTIC` | Tokens per answer | Decode median (min to max), tok/s | Tokens/pass |
|---|---|---|---|
| 0 (production) | 128 | 31.07 (30.96 to 31.14) | 1.75 to 1.78 |
| 0 (production) | 256 | 32.41 (31.38 to 32.59) | 1.98 to 2.01 |
| 1 | 128 | 32.04 (31.58 to 32.43) | 1.69 to 1.75 |
| 1 | 256 | 32.66 (32.33 to 33.09) | 1.95 to 2.04 |

- The answer length carries the acceptance difference: 256-token answers give 2.0 tokens per pass in both numerics, 128-token
  answers 1.7 to 1.8. The first tokens of the summary are accepted less often than the later ones. The numerics move
  the rate by 0.3 to 3 % (the 128-token cell with exact numerics is 3 % above production; the spread of one cell is
  up to 3 %), not the acceptance.
- The anchor of 33.7 came from 256-token answers; with the same length the build gives 32.4 (production) and 32.7
  (exact numerics), 3.9 and 3.1 % below 33.7, inside the 5 % tolerance. The gap to the 128-token value of the table above
  (30.8) is the answer length, not a regression of the code or of the merge.
- The prompt of the point is kept: `work/corpus/anchor-ornith-16k-prompt.txt` (15,179 tokens, 50,862 characters, sha256
  prefix `561ec95194e0881e`; the head line of `scripts/bench-anchors.py` plus a corpus slice), for later comparisons.
- The first run of the table above started under a load of 14.8 and the follow-up under 13.3 (builds just before); the
  A, B and old-base results agree within 0.3 %, so the load did not move them.

Decision (replaces the anchor decision above): the Ornith decode anchor is 32.4 tok/s, measured with the answer length
of the first anchor (256 tokens) on production numerics on the branch of PR A, because an agent's answers are long and
the 128-token value understates the rate of the later tokens; 33.7 is not reproduced exactly (-3.9 %), and the
installer quotes the number the code gives today. Both values lie inside the plus or minus 15 % range of the estimate.
