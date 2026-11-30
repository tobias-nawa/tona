# Inkling-2-Mini expert overlap in a verify block (CPU oracle, 2026-11-30)

Issue #49, follow-up of [77](../77-inkling-speed.md) lever 3. A routing measurement on the CPU oracle, no GPU. No speed
is measured: the tok/s column is arithmetic on the measured expert counts.

## Plan (written before the run)

- Question: how many distinct experts do w consecutive tokens use at one layer visit, and how many experts does one
  core layer share between its three passes? The first sets the bytes of a DSpark verify step, the second says whether
  a cache could help across passes.
- Scope: two prompts of 2,048 tokens each, teacher-forced through `ref::Inkling2Oracle` (IQ3_S file), the experts chosen at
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

## Test conditions

Filled after the run (`tools/hw_report.py`, `tools/quiet_check.py` before and after).
