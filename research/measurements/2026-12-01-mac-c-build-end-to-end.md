# Mac: build with the LiLiCorr drafter and `mvm_NVFP4` (C) against the build without it, end to end (#36, #38)

Question: what does the C build (the Metal LiLiCorr drafter and the half-precision NVFP4 matrix kernel for Bolt, branch of PR C
merged with the depth-cost branch) give in decode tok/s of Bolt and Ornith, against the same sources without C. The speed
numbers of the pull request text of C come from here.

## Plan (written before the run)

Builds: `old` is the depth-cost branch as pushed (`mtl-depth`), `c` is its merge with C (`mtl-depth-c`, merge commit
`324e19c1`). Both run with `TONA_METAL_COSTS=0` (the old table for Ornith; Bolt has none), so the idle fit does not differ
between the arms. `TONA_METAL_BATCH_MULTI=1`, production numerics, 128 tokens, 4 rounds (1 prefill, 3 reuse), the code-summary
prompts of the earlier A/B.

Arms: `old`; `c` (the build with C, no drafter: it isolates the half-precision NVFP4 kernel in the verify passes of width 4 and
more); `cd` (build with C and `--dflash` with the LiLiCorr file, one slot only: the drafter is the single-slot path).

Cells and starts: Bolt 4K x 1 (arms `old`, `c`, `cd`), 4K x 2, 4K x 4 (`old`, `c`), 16K x 1 (`old`, `c`, `cd`): 3 starts per arm,
arm order rotating by start; Ornith as control (C changes no Ornith kernel): 4K x 4 and 16K x 1, arms `old`, `c`, 2 starts each;
rule 3, text identity under `TONA_DETERMINISTIC=1`: Bolt 4K x 1 (`old`, `c`, `cd`) and Ornith 4K x 4 (`old`, `c`), 1 start each.
43 server starts; Bolt about 4 min per start, Ornith about 3 min: about 3 h.

Size: the effect to resolve is the C file's +20 % (`cd`, from its own run: 20.9 to 25.0 and 18.3 to 22.3 tok/s) and the kernel
effect of 21 to 33 % less time per verify pass of width 4 to 8 (the sweep of this series); both far above the spread of 0.5 to
2 % of the starts, so 3 starts per arm and cell is the smallest number that still shows the spread of an arm. The Ornith control
needs only to show no change (+-2 %), 2 starts.

Expectation: Bolt `c` against `old`: +8 to +20 % at 4K x 2 and 4K x 4 (more tokens per pass reach width 4 or more there), 0 to
+5 % at one slot (few verify passes of width 4 or more without a drafter); `cd` against `old` +20 % at 4K and 16K (the C file);
Ornith `c` against `old` 0 +-2 %; deterministic texts equal in all arms of a model (the half-precision kernel is off under
`TONA_DETERMINISTIC=1`, C file section 2).

Rule 3 (C changes numbers in production numerics: the half-precision matrix multiply in verify passes of width 4 or more): the
10,000-token NLL and KL check of `mvm_NVFP4` is `2026-11-28-mac-bolt-lilicorr.md` section 1 (95 % upper bound of the mean
difference +0.0006 code and shell text); the kernel is unchanged by the port (the C file checks the widths: 0 rows not
bit-identical). It is not repeated here; the deterministic identity above checks that the other changes did not alter numbers.

Active tooling: `TONA_METAL_COSTS=0`, `TONA_METAL_BATCH_MULTI=1`, `ab_load` load log per start, `quiet_check` before every start:
when it says "do not measure" the run pauses and goes on with the same case later (no case is dropped); `hw_report` and
`quiet_check` before and after the whole run in `2026-12-01-mac-c-build-end-to-end-logs/stage-b/`.
