# Promotion bonus in the CUDA share model on the RTX 4090 VM (2026-12-01)

## Plan (written before the runs)

Question: does pricing a copy of a missed expert below its transfer time (it stays in its slot and can be a hit next time)
recover the Coder W4 and Bolt W4 pass time that the share-model pricing (b04b3b57) lost against the older head, which
the cache warm-up explains?

- Change: `ShareModel::promote_reuse` (`TONA_CUDA_PROMOTE_REUSE`, default 0 while planned, 0.5 after the result): the copy of an expert costs
  `max(0, pcie_per - promote_reuse * (cpu0 + cpu_per))`. 0 is the code of `feat/cuda-adaptive` 6ec0f293.
- Scope: Coder and Bolt, widths 1 and 4, prompt 256, 400 generated tokens, context 2048, default keep (the adaptive path).
  Arms: base (binary of 6ec0f293), reuse 0.5, reuse 1.0; 4 rounds, arm order rotated per round; one run at a time on the VM.
- Expectation: reuse 0 equals base within 1 % (same code). A bonus moves misses from the CPU to the copy path: the Coder W4
  pass time falls toward the older head (15.3 ms, from 15.6 here) if the warm-up is the cause, at most 2 % at W1; Bolt W4 by
  up to 3 %. A result above +2 % slower at any width drops the bonus (with its cause measured first).
- Size: 2 models x 2 widths x 3 arms x 4 rounds = 12 runs per model of about 90 s each (about 40 minutes), enough for a 2 %
  difference at the spread of 0.3 ms or less seen in earlier runs (sd 0.1 to 0.3 ms on 15 to 16 ms).
- Tooling: `bench.sh` (`tona-bolt-bench`, `--widths 1,4`), `quiet_check.py` before and after, load log in the run files.

## Result

Decode ms per pass, mean (sd) of 4 rounds, arm order rotated per round, prompt 256, 400 generated tokens, context 2048, default keep.
quiet_check before and after each model: ok, unchanged.

| Model | width | base (6ec0f293) | reuse 0.5 | reuse 1.0 |
|---|---|---|---|---|
| Coder | 1 | 10.54 (0.01) | 10.49 (0.01), -0.5 % | 10.49 (0.00), -0.5 % |
| Coder | 4 | 15.51 (0.14) | 15.17 (0.01), -2.2 % | 15.16 (0.01), -2.3 % |
| Bolt | 1 | 10.57 (0.06) | 10.54 (0.05), -0.3 % | 10.51 (0.01), -0.6 % |
| Bolt | 4 | 16.98 (0.26) | 16.51 (0.04), -2.8 % | 16.51 (0.03), -2.8 % |

The expectation (Coder W4 toward 15.3 ms, Bolt W4 by up to 3 %, nothing slower) holds: both models gain 2 to 3 % at width 4 and
0.3 to 0.6 % at width 1, and the spread of W4 shrinks from 0.14 and 0.26 ms to 0.01 and 0.04 ms (the base arm of Bolt W4 rose
over the rounds, 16.65 to 17.28 ms: the cache warm-up the bonus removes). 0.5 and 1.0 are the same within the spread.
The expert placement does not change numbers (placement-invariant), so no quality check applies.

Not measured: Ornith, longer prompts, 36-SM GPUs, the effect on the price tracker over long sessions. Default 0.5.
