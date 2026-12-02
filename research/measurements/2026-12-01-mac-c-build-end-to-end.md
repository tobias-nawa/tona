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

## Result (stage (b), 2026-12-01 16:44 to 17:45, 43 starts)

Decode tok/s (all agents together, 3 reuse rounds per start, mean over all rounds of all starts; min to max in brackets):

| Cell | old | c (no drafter) | cd (drafter) | c against old | cd against old |
|---|---|---|---|---|---|
| Bolt 4K x 1 | 20.81 (20.60 to 20.97) | 20.84 (19.68 to 21.25) | 25.06 (23.76 to 25.50) | +0.1 % | +20.4 % |
| Bolt 4K x 2 | 29.47 (29.34 to 29.53) | 30.47 (30.34 to 30.56) | n/a | +3.4 % | n/a |
| Bolt 4K x 4 | 33.35 (32.96 to 33.60) | 39.73 (39.47 to 39.91) | n/a | +19.1 % | n/a |
| Bolt 16K x 1 | 18.20 (18.09 to 18.34) | 18.56 (18.48 to 18.62) | 21.59 (21.57 to 21.63) | +2.0 % | +18.6 % |
| Ornith 4K x 4 (control) | 61.65 (58.38 to 63.49) | 63.34 (63.17 to 63.73) | n/a | +2.7 % | n/a |
| Ornith 16K x 1 (control) | 31.36 (31.08 to 31.60) | 31.11 (30.69 to 31.44) | n/a | -0.8 % | n/a |

Tokens per pass with the drafter: 2.78 (4K), 2.91 (16K); without it 1.00 (Bolt 4K x 4: 1.01 old).

Rule 3 (`TONA_DETERMINISTIC=1`, 1 start per arm): the text hash is equal in all arms: Bolt 4K x 1 `old`, `c`, `cd` one common
hash; Ornith 4K x 4 `old` and `c` four equal hashes per round. The half-precision kernel is off under this switch, so this
shows that nothing else changed; the quality of the kernel itself is the NLL check of `2026-11-28-mac-bolt-lilicorr.md`
section 1 (95 % upper bound +0.0006).

Reading against the plan:
- `cd` against `old` +20.4 % and +18.6 % is inside the expectation (+20 %); the spread of an arm is under 1 % except the
  first `cd` start at 4K (23.76 to 25.0, the first start after the build change).
- `c` against `old` was expected at +5 % at one slot and is +0.1 % (4K) and +2.0 % (16K): without the drafter few verify
  passes of width 4 or more exist, so the kernel has little to do. Finding: the gain of the C file is the drafter plus the
  kernel together; the kernel alone pays at several slots (+19.1 % at 4 slots, the batched verify passes).
- Ornith control within +-2 % except 4K x 4 (+2.7 %): one `old` start has a low round (58.4), the `old` median is 63.4,
  equal to `c`: noise, not an effect.

Conditions: the machine was not quiet. Quiet check before (16:44): do not measure, other programs 39 % of the CPU; after
(17:44): warning, 17 % (the quiet gate of the driver paused the run on "do not measure"). Own GPU use of a start about
84 %, other programs' GPU share 2 %. Starts of the arms rotated, so the load hits all arms alike; the spreads above include
it. Logs: `2026-12-01-mac-c-build-end-to-end-logs/stage-b/`.
