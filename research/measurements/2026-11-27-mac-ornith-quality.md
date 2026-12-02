# Mac: quality of Ornith 1.5 35B-A3B on Metal, prefill passes against the exact path (#75)

## Plan (written before the run)

- **Scope**: `tona-width-nll` (made architecture-neutral in this branch) teacher-forces each text through two Metal
  backends of `ornith-1.5-35b-a3b` (Q4_K_M) in lockstep. A runs passes of 1 token: f32 kernels, the path every decode
  step of Ornith takes (no drafter, so decode is always width 1). B runs passes of 8 tokens with the default
  `TONA_METAL_MMA=1`: the half MMA mat-vec for chunks of up to 8 tokens, the path of every prefill pass. Prefill of 8
  tokens in both, then 10,000 predicted tokens per text. Texts: `work/quality/code.txt`, `shell.txt`, `text.txt`, the
  files of the Coder's check (`2026-11-12-mac-mma-quality.md`), unchanged. Evaluation with `scripts/nll-compare.py`
  (block bootstrap, blocks of 64 tokens, 4,000 draws, fixed seed). Duration: 3 × 10,000 tokens, A at about 25 to
  50 tok/s, B in passes of 8: 30 to 60 minutes.
- **Thresholds** (docs/backends/README.md#checks, item 2, fixed before the run), per text, on the 95 % interval of the
  mean Δ(−log p) = B − A: upper end below 0.01 nats: pass; mean below 0.01 with the upper end at or above: undecided;
  mean at or above 0.01: fail. KL and top-1 reported.
- **Expectation**: the Coder's same check gave mean Δ 0.000 to 0.008 nats per text. Ornith's matrices are Q4_K and
  Q6_K, decoded exactly in half up to `d * scale`; the activations lose precision. Expected mean Δ 0.000 to 0.008,
  top-1 equal in 96 to 99.5 %; a text above 0.01 is a finding.
- **Correctness first** (before this run, `tona-check` against `cpu/ref_qwen35moe.cpp`): 39 of 39 steps top-1 equal on
  the real model, worst relative deviation 4.53e-06; mini model 207 of 207 and a 1,878-token prompt 1,918 of 1,918.
- **Active tooling**: `TONA_METAL_MMA=1` in B only (set by the tool before creating B); no profiler, no diagnostics.

## Result (2026-11-27 02:38 to 04:38)

Quiet check before (02:38:22): warning, other programs 8.4 % of all CPU threads; after (04:38:24): warning, load
average 2.89. Test conditions, the per-token rows (`ornith-mma.txt.gz`, format of `TONA_MULTI_DUMP`) and the
evaluation in `2026-11-27-mac-ornith-quality-logs/`.

**Deviation from the plan**: the run hit its 2 h timeout after 22,185 rows: code and shell complete (10,000 tokens
each), text 2,185 tokens. The pace was about 3 tokens per second of both backends together, against the 25 to 50
expected for A alone: the two backends map the 21.7 GB file twice in one process, and with the other programs' memory
the OS evicted pages of both mappings. A single backend decodes 39.5 tok/s (smoke test of
`2026-11-27-mac-ornith-anchors.md`). Text was evaluated on its 2,185 tokens; `scripts/nll-compare.py` names it
"Conversation A" in its own run because the script handles two texts per file.

| Text | Tokens | Mean Δ(−log p) B − A [95 %] | KL [95 %] (p99) | Top-1 equal | Verdict |
|---|---|---|---|---|---|
| code | 10,000 | −0.0001 [−0.0022, +0.0019] | 0.0035 [0.0032, 0.0039] (0.041) | 98.09 % | pass |
| shell | 10,000 | +0.0014 [−0.0009, +0.0038] | 0.0038 [0.0034, 0.0042] (0.040) | 97.65 % | pass |
| text | 2,185 | +0.0001 [−0.0061, +0.0058] | 0.0067 [0.0055, 0.0080] (0.046) | 95.70 % | pass on fewer tokens than planned |

Read against the plan: every mean inside the expected 0.000 to 0.008 nats and every upper end below 0.01, so the
half MMA mat-vec of the prefill passes passes the rule for Ornith as it did for the Coder. Top-1 of text (95.7 %) is
just under the expected 96 to 99.5 %, on a fifth of the planned tokens; its interval decides, and it passes.
