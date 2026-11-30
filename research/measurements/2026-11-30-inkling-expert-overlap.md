# Inkling-2-Mini expert overlap in a verify block (CPU oracle, 2026-11-30)

Issue #49, follow-up of [77](../77-inkling-speed.md) lever 3. A routing measurement on the CPU oracle, no GPU. No speed
is measured: the tok/s column is arithmetic on the measured expert counts.

## Plan (written before the run)

- Question: how many distinct experts do w consecutive tokens use at one layer visit, and how many experts does one
  core layer share between its three passes? The first sets the bytes of a DSpark verify step, the second says whether
  a cache could help across passes.
- Scope: two prompts (planned 2,048 tokens each; cut to 1,152 code and 1,024 prose tokens, see Changes), teacher-forced through `ref::Inkling2Oracle` (IQ3_S file), the experts chosen at
  all 48 visits of every token recorded (`Trace::experts`). Code: C++ sources of the engine (`ref_ops.cpp`,
  `ref_inkling_ops.cpp`, generator). Prose: the README and the user docs of the repository. Tokenized with
  `tona-tokenize --no-special`, first 2,048 ids. One run per prompt (deterministic). The probe is a 50-line program
  that links the oracle libraries of the tree at `45f6b2b5` (`origin/feat/inkling-a`); it writes the 48 x 8 expert ids per
  token and changes nothing in the oracle.
- Duration: about 1.4 s per token (oracle, run of 2026-11-29), 4,096 tokens: about 100 min as a `cpu` job in the queue.
- Metrics, per visit, windows of w = 1 to 8 consecutive tokens (every start position): distinct experts. Two
  baselines: windows of w tokens spaced 97 apart (same expert popularity, no adjacency), and independent routing
  128 x (1 - (15/16)^w). Per core layer: experts shared by pass 1 and 2, 1 and 3, 2 and 3 at the same token (chance
  0.5 of 8); experts shared with the previous token (chance 0.5). Bytes of a verify step: the expert tensors of
  each visit's layer (file sizes, 19.95 GB for all experts of the 48 visits) x distinct / 128, plus 1.64 GB of
  non-expert weights and 0.4 GB for the drafter step. Speed = L x 315 GB/s / bytes, L = (1 - a^w) / (1 - a) for a
  per-token acceptance a of 0.70, 0.75, 0.80 (a = 0.75 gives L = 3.6 at w = 8, the length vLLM reports; 77 section 5).
- Expectation: the independent value is exact for uniform routing; I expect the adjacent figure between 0.75 and 1.0
  times it at w = 8 (35 to 52 distinct of 128), with no prior trace of this model to cite: the bound comes from the
  property that a sigmoid router with a selection bias is trained for balanced use, which keeps the spaced value close to the
  independent one. Pass overlap 0.5 to 1.5 of 8. A result outside this is a finding.
- Decision rule: adjacent bytes at w = 4 to 8 at least 0.9 x independent: the verify step stays near the first rows of the
  table in 77 (1.03 to 1.20 x of 109 passes/s) and the drafter is worth building for latency, not bandwidth. At most 0.7 x:
  1.4 x or more at w = 8.
- Active tooling: none (no `TONA_*` variable; OpenMP default threads).

## Changes to the plan

The first job ran 3.6 s per token on a loaded machine (planned 1.4) and held the cpu slot. It was stopped at 1,152 code
tokens (the file holds whole tokens only; the last 64-token write was partly flushed) and the prose run was queued
separately with 1,024 tokens (0.7 s per token on a quieter machine). The routing is deterministic: the load changes
only the duration. Nothing else changed.

## Test conditions

Output of `tools/hw_report.py` before the first job (the machine was shared; the cpu kind ran alone in its kind):

- CPU Ryzen 9 9950X (16 cores / 32 threads), RAM 60.5 GiB, 51.8 GiB available before the run, Fedora 44, kernel 7.3.4.
  The GPU was not used.
- `tools/quiet_check.py` before: warning (load average 8.0). After the prose run: warning (load average 40.4, swapping 2
  pages per second), other jobs of the queue ran on the GPU side. A routing count does not depend on the load.
- Tree: oracle libraries of `45f6b2b5`, probe program outside the repository.

## Result

Distinct experts per layer visit for w consecutive tokens (mean over all visits and start positions; code 1,152 tokens, prose
1,024 tokens; the two prompts agree to 0.1). Adjacent = consecutive tokens, spaced = tokens 97 apart (the same expert
popularity, no adjacency), independent = 128 x (1 - (15/16)^w).

| w | adjacent (code / prose) | spaced | independent | adjacent / independent |
|---|---|---|---|---|
| 1 | 8.0 / 8.0 | 8.0 | 8.0 | 1.00 |
| 2 | 12.8 / 12.8 | 14.2 / 14.1 | 15.5 | 0.83 |
| 3 | 16.5 / 16.5 | 19.3 / 19.3 | 22.5 | 0.73 |
| 4 | 19.7 / 19.7 | 23.8 / 23.9 | 29.1 | 0.68 |
| 6 | 25.1 / 25.0 | 31.3 / 31.8 | 41.1 | 0.61 |
| 8 | 29.5 / 29.6 | 37.4 / 38.5 | 51.6 | 0.57 |

By group at w = 8 (code / prose): prelude 35.9 / 37.1, core 28.7 / 28.8, coda 27.9 / 26.4.

| Measure | Code | Prose | Chance |
|---|---|---|---|
| Experts shared with the previous token at one visit (of 8) | 3.21 | 3.21 | 0.50 |
| One core layer, pass 1 and 2 (of 8) | 4.77 | 4.84 | 0.50 |
| One core layer, pass 2 and 3 | 4.79 | 4.51 | 0.50 |
| One core layer, pass 1 and 3 | 3.77 | 3.67 | 0.50 |
| Distinct experts of one core layer over the 3 passes (of 24) | 13.9 | 14.1 | 22.5 |

DSpark verify step at 315 GB/s (bytes: 1.64 GB non-expert + experts of the measured union + 0.4 GB drafter; speed =
L x 315 / bytes, L = (1 - a^w) / (1 - a)). Code and prose differ by at most 1 tok/s; the table is prose.

| w | bytes per step (measured / independent) | tok/s at a = 0.70 / 0.75 / 0.80 | against 109 (a = 0.75) | independent, a = 0.75 |
|---|---|---|---|---|
| 1 | 2.89 GB | 109 | 1.00 | 109 |
| 2 | 4.02 / 4.46 GB | 133 / 137 / 141 | 1.26 | 124 |
| 3 | 4.60 / 5.55 GB | 150 / 158 / 167 | 1.45 | 131 |
| 4 | 5.08 / 6.58 GB | 157 / 170 / 183 | 1.55 | 131 |
| 6 | 5.90 / 8.44 GB | 157 / 176 / 197 | 1.61 | 123 |
| 8 | 6.59 / 10.09 GB | 150 / 172 / 199 | 1.58 | 112 |

## Reading

- Outside the expectation (0.75 to 1.0 of independent at w = 8): the measured value is 0.57 and the spaced value is 0.73,
  so about half of the saving is the unequal use of experts and half is adjacency. Adjacent tokens share 3.2 of 8 experts
  (6 times chance). The decision rule ("at most 0.7 x: 1.4 x or more at w = 8") holds: 1.5 to 1.6 x at w = 4 to 8.
- The optimum is flat from w = 4 to 8 (170 to 176 tok/s at a = 0.75). w = 4 gives 95 % of it with a verify batch of
  4 and a shorter drafter run, so the first program takes w = 4.
- The passes of one core layer share 4.5 to 4.8 of 8 experts (passes 1 and 2, 2 and 3) and 3.7 of 8 (1 and 3): a token
  needs 14 distinct experts of 24 reads at a core layer. In decode this saves no bytes (the reuse distance is the other 11
  core visits, about 600 MB against 32 MB of cache, 77 section 1). In prefill and in an expert cache of the 12 GB class
  (experts in RAM) it matters: one cache key per physical layer, not per visit.
- Limits: one acceptance rate per w from a geometric model, taken from the reported lengths (3.6 at w = 8); the real
  acceptance of the Inkling drafter on Tona's prompts is not measured. Two prompts, one model file (IQ3_S), prompts
  without a chat template. The bandwidth ceiling is 315 GB/s with 100 % efficiency; both the verify step and the single
  pass sit below it in practice, the ratio is the claim, not the absolute value.

## Files

The routing logs (`code.routes.bin`, `prose.routes.bin`, uint16 [token][48 visits][8 experts], 0.8 MB each) and the
probe stay under `work/` (ignored).
