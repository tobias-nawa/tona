# Mac: correctness and quality of Bolt 74B-A9B on Metal (#75)

These are the checks of `engine/backend/metal/AGENTS.md` (items 1 to 3) on the mini and the real model, and the
reasoning for the quality evidence. They ran as checks, not as a planned speed measurement, so the file has no
expectation section; the thresholds are those of the checks themselves (top-1 equal in every step, rows bitwise equal,
states byte-equal). Summaries of each run are in `2026-11-27-mac-bolt-quality-logs/` (the step lines left out).

## Checks (2026-11-27 05:44 to 06:12)

Model: `nemotron-bolt-74b-a9b-24gb` (22.0 GB, NVFP4 / IQ2_XXS / Q8_0 / F32), mini model `tools/get_model.py mini-bolt`
(random weights, NVFP4 Mamba-2 projections, 8 blocks). Prompt `def fibonacci(n): return n if n < 2 else`.

| Check | Mini Bolt | Real Bolt |
|---|---|---|
| top-1 against `cpu/ref_nemotron_h.cpp` | 213 of 213, worst relative deviation 6.31e-07 | 45 of 45, worst 3.20e-07 |
| widths, `TONA_DETERMINISTIC=1`, 1 slot | 434 rows, 0 not bit-identical | 253 rows, 0 not bit-identical |
| widths, 2 slots | 835 rows, 0 not bit-identical | 510 rows, 0 not bit-identical |
| prefill cuts, `TONA_PREFILL_CHUNK=64` | 3 rounds, state byte-equal | 3 rounds, state byte-equal |
| prefill cuts, 2,385-token prompt (default chunk) | | 3 rounds, state byte-equal |

Coder and Ornith stay bit-identical with this branch against `mac/ornith` (`TONA_DETERMINISTIC=1`: mini and real
models, widths, MTP dumps byte-identical); the only difference in the logs is one arena wait line of the Coder during
the model download.

## Quality: which path changes numbers

The decode path of Bolt is f32 and matches the reference to 3e-07. Two variants could change numbers:

- **The half MMA mat-vec** (`TONA_METAL_MMA`, passes of 4 or more tokens outside the prefill): Bolt has no drafter,
  so every decode pass is 1 token wide, and the prefill runs GEMMs (`gemm_` in `arch/nemotron_h/pass.mm`). The server
  never takes the MMA path with Bolt, so its width check (`tona-width-nll`, as for the Coder and Ornith) is not run.
  It would also not fit: two Bolt backends in one process exceed the 26.8 GB working set; the same setup with Ornith
  ran at about 3 tokens per second (`2026-11-27-mac-ornith-quality.md`).
- **The prefill** (f32 GEMMs and `attend_flat`, other summation orders than the decode mat-vecs): `tona-check
  --prefill` compares −log p of every prefilled token with the decode run.

| Prompt (from `work/quality/code.txt`) | Model | Mean −log p prefill / decode | Mean abs. difference | Tokens over 0.01 | Largest | Decode after it, top-1 equal |
|---|---|---|---|---|---|---|
| 88 tokens | Bolt | 0.49731 / 0.49731 | 1.10e-05 | 0 | 6.89e-05 | 45 of 45 |
| 2,385 tokens | Bolt | 1.42324 / 1.42362 | 3.64e-03 | 198, the first at position 769 | 0.269 | 1,192 of 1,193 |
| 2,460 tokens | Ornith, same build | 1.41575 / 1.41610 | 5.90e-03 | 326, the first at position 880 | 0.565 | 1,228 of 1,231 |

Read: the prefill is not worse than the decode on average (0.0004 nats lower with Bolt, 0.0003 with Ornith); the
spread grows after several hundred tokens, as summation-order differences flip a close expert choice and the
recurrent state carries it on. Ornith shows more of it than Bolt with the same f32 GEMM kernels, so it is a property
of the shared GEMM prefill, not of Bolt's module. A bootstrap interval as in `scripts/nll-compare.py` needs per-token rows,
which `tona-check` does not write; it is not given here.
