# Inkling-2-Mini CPU oracle against llama.cpp b12828 (logits, 2026-11-29)

Issue #49, step 4. A correctness check, not a speed measurement: no rate is claimed.

## Plan

- Scope: two fixed prompts (code, 157 tokens; prose, 94 tokens), teacher-forced, the logits of the last 64 positions of
  each. One run per prompt and engine, both deterministic. The CPU oracle (`tona-logits-dump --oracle`) against
  llama.cpp b12828 (commit `2881150433e3`, CPU only: `--mode cpu`, no layers on the GPU), same GGUF (IQ3_S file).
  Not yet in this run: the 64-step decode after a long prompt and the 32K prompt of the note.
- Expectation: top-1 equal on at least 95 % of positions and mean KL(llama.cpp || oracle) below 0.01 nats. Source: the
  oracle follows the unfused graph of llama.cpp in F32 with double dot products; llama.cpp uses F32 SIMD dots and
  integer dot products on the quantized weights with Q8 activations, so a small distance is the quantization of
  its activations. Outside that range is a finding (a wrong op), not noise.
- Active tooling: none beyond the dump programs (`TONA_*` variables: none). The oracle returns the padded vocabulary
  width, the rows beyond the tokenizer's vocabulary are `-inf`; they are cropped before the comparison.

## Test conditions

Output of `tools/hw_report.py` (the machine was shared with other jobs, the queue ran this alone in its kind):

- CPU Ryzen 9 9950X (16 cores / 32 threads), GPU RX 9060 XT gfx1200 (not used by either run), RAM 60.5 GiB, 47.4 GiB
  available, Fedora 44, kernel 7.3.4.
- Load average before the run 13.3 (lagging), other programs 16 % of the threads, swap in use 6.8 GiB.
- `tools/quiet_check.py` before: warning (18.6 % of the threads used by others, load 13.3, 1.3 GiB VRAM held, swapping).
  After: not run. The run is a numerical comparison; the load only changes its duration.
- Commit of the oracle: the tree after `ec5111fb` with the padded-vocabulary change.

## Result

| Prompt | Positions | Top-1 equal | Mean abs logit difference (mean removed) | Largest | KL mean | KL largest |
|---|---|---|---|---|---|---|
| prose | 64 | 96.9 % (62 of 64) | 0.126 | 2.09 | 0.0024 | 0.018 |
| code | 64 | 100 % | 0.193 | 5.42 | 0.0012 | 0.027 |

Both inside the expectation. The oracle takes about 1.4 s per token (all cores; this is the oracle, not a product
rate). The largest differences sit on rare tokens far from the top; the two prose positions with different top-1 are
checked in the next run against llama.cpp's own noise (a second llama.cpp mode) to tell a tie from an op error.

## Reading

All new ops are in the path (depth attention, loop controller and messages, short convolutions with dynamic taps,
relative-bias attention with sink, SITU MoE, soft cap). A wrong op would move the distribution far outside KL 0.01; none
does. Open: per-block comparison against llama.cpp tensors (`cb` names) to bound the remaining distance, and the long
prompts.
