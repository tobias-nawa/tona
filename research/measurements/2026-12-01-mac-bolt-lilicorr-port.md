# Mac: LiLiCorr drafter for Bolt on Metal, rebuilt on main's drafter interface (PR C, #36, #38, #42)

The Metal DFlash drafter, the LiLiCorr scorer and `mvm_NVFP4` of
[2026-11-28-mac-bolt-lilicorr.md](2026-11-28-mac-bolt-lilicorr.md) moved onto the branch of PRs A and B. The shared
hooks of the old branch (`Backend::draft_tokens()`, `draft_probs()`, `PassCosts::draft`, the scorer branch in
`Generator::draft_dflash`) are not carried: main has `Backend::draft_lilicorr_result()` and `PassCosts::dflash_pass`
and `dflash_drf`, and main's version of the three shared files (`backend.h`, `draft.cpp`, `generator.cpp`) wins. The
Metal backend of Bolt implements main's interface instead. The kernels, the quality check of `mvm_NVFP4` (rule 3) and the
64K measurement stay as in the old file; this file checks that the port did not change them.

## Plan

### 1. Correctness (Mac)

- **Scope**: `test_dflash_metal` (synthetic Bolt and real Bolt with the official LiLiCorr file: anchor, GPU against
  CPU scorer, end to end, save/load/stash), `ctest -L unit`, `tona-check --widths 7` and `--prefill 7` on the real
  Bolt (the `mvm_NVFP4` path with `TONA_DETERMINISTIC=1`). Expected duration 20 min.
- **Expectation** (source: old file, "Correctness checks"): anchor rel diff 2.27e-07 (synthetic), GPU against CPU
  scorer 7/7 tokens identical with max |dp| 8.94e-08 (synthetic) and 1.73e-06 (real), e2e 7/7; `ctest` all passed;
  widths and prefill 0 rows not bit-identical as in PR A. Anything else is a finding.
- **Active tooling**: `TONA_DETERMINISTIC=1` for the width and prefill checks, `TONA_LILICORR_CHECK` unset.

### 2. Speed regression check (the decision: does the port keep the old gain)

- **Scope**: one server start per point, `nemotron-bolt-74b-a9b-24gb`, `TONA_SEQS=1`, 4 rounds (round 0 prefill, rounds
  1 to 3 decode at depth), 256 tokens, the code-summary corpus of the old run: `4K` and `16K`, arms `base` (no drafter)
  and `lilicorr` (`--dflash`), plus the 4K identity pair under `TONA_DETERMINISTIC=1` (`base-det` against
  `lilicorr-det`). 6 server starts, about 15 min. 64K is not run again: the port changes no kernel and no
  scheduling, and the 64K point is mostly two 20-minute prefills (decision in the results). `hw_report` and
  `quiet_check` before and after; other load logged as sums.
- **Size arithmetic**: Bolt 21 GB resident, LiLiCorr file 1.0 GB, 4K and 16K KV below 1 GB (as in the old run, which
  fit the 32 GB Mac); logs about 100 KB.
- **Expectation** (source: old file, Section 3 result; tolerance ±5 % on the rates): base decode 4K 20.74, 16K 18.14
  tok/s; LiLiCorr decode 4K 25.08 (+20.9 %), 16K 22.30 (+22.9 %), tokens per pass 2.81 and 3.00; prefill unchanged
  within 1 %; the deterministic pair has equal answer hashes. A LiLiCorr arm slower than base or different hashes
  block the PR.
- **Active tooling**: `ab_load.LoadLog` at every server start (process lists stripped), `TONA_DETERMINISTIC=1` only in
  the `-det` arms, no profiler, `TONA_LILICORR_CHECK` unset. No build or other GPU job during the run.

## Results

### 1. Correctness (commit `870e6b6d`, `TONA_DETERMINISTIC=1` for the width and prefill checks)

| Check | Result |
|---|---|
| `test_dflash_metal` synthetic Bolt | GPU against CPU scorer 7/7 tokens identical, max abs dp 8.94e-08; e2e 7/7 tokens equal; ok |
| `test_dflash_metal` real Bolt with the official LiLiCorr file | GPU against CPU scorer 7/7 identical, max abs dp 1.73e-06; Metal DFlash and LiLiCorr 14.55 ms (CPU scorer alone 225.74 ms); ok |
| real Bolt `--ref 4 --widths 7`, 1 and 2 slots | 0 of 206 and 0 of 430 rows not bit-identical |
| real Bolt `--prefill 7` | 71 tokens, max abs d nll 9.60e-05, top-1 equal in 36 of 36 steps |
| `ctest -L unit` | 93 of 93 passed |

All inside the expectation (synthetic max abs dp and real max abs dp equal the old file's values, the width and prefill
rows equal PR B's).

### 2. Speed regression check (production numerics, 4 rounds, 256 tokens, decode median over rounds 1 to 3)

| Context | Base decode (tok/s) | LiLiCorr decode (tok/s) | Gain | Tokens/pass | Prefill base / LiLiCorr (tok/s) | Expectation |
|---|---|---|---|---|---|---|
| 4K (3,377 tokens) | 20.91 (20.89 to 20.94) | 25.00 (25.00 to 25.00) | +19.6 % | 2.84 | 124.1 (cold start) / 163.7 | 20.74 / 25.08 / +20.9 %: ok |
| 16K | 18.31 (18.26 to 18.32) | 22.32 (22.31 to 22.36) | +21.9 % | 3.04 | 156.0 / 155.7 | 18.14 / 22.30 / +22.9 %: ok |
| 4K `TONA_DETERMINISTIC=1` | 20.87 (20.79 to 20.92) | 21.97 (21.95 to 22.00) | +5.3 % | 3.00 | 164.9 / 164.0 | identical hashes: yes |

- Deterministic pair: answer hashes equal (`0x43f08cad5609d2b4`) in all rounds. 16K production hashes equal.
- Finding: at 4K with production numerics the answer hash of the LiLiCorr arm differs from base
  (`0xe7194a368d89fe14` against `0x43f08cad5609d2b4`). Verify passes of width 4 to 8 run `mvm_NVFP4` (half MMA) there;
  the width 1 base pass does not, and under `TONA_DETERMINISTIC=1` (MMA off) the hashes are equal. Its quality gate is
  rule 3 of the old file (Section 1 there, unchanged kernels); no new number is claimed here.
- Finding: the first base prefill (124.1 tok/s) is below the other five (155.7 to 164.9). It is the first server start
  of the run, with the weights not yet in the page cache; decode rates of that arm are in line with the others.
- 64K not re-run (decision below). Tokens per pass 2.84 and 3.04 against 2.81 and 3.00 in the old run.

Decision: the port keeps the old gain (within the 5 % tolerance at 4K and 16K, prefill unchanged, deterministic hashes
equal), so the PR carries the Metal LiLiCorr drafter on main's interface.

Decision: 64K is not repeated, because the port changes no kernel and no scheduling, the 4K and 16K points reproduce the
old values within 1.5 %, and the 64K point costs about 45 minutes of prefill; the old 64K row (+3.5 %) stays the
reference.

### Test conditions

Speed run 2026-12-01 05:38 to 05:48, commit `870e6b6d` (PR C worktree), `hw_report` and `quiet_check` before and after
in `2026-12-01-mac-bolt-lilicorr-port-logs/cond-before.txt` and `cond-after.txt`. Quiet check before: warning (other
programs 17.0 % of all CPU threads, load 3.93, GPU 5 % busy); after: warning (10.8 %, load 2.77). The load came from
the preceding build and checks of this series and from other programs; the run was measured as is. The correctness checks
ran 05:35 to 05:37 on the same commit (load 9.21 at the start, from the build just before).
