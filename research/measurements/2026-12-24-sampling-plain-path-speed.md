# Speed of the plain request path after the sampling fields (#1639)

Date: 2026-12-24

## Plan (written before the run; the card pair of it was dropped, see Result 1)

- **PROOF:** a request that sets none of the new fields (penalties, `min_p`, `logit_bias`) must cost nothing. Arm A is
  the build of the merge base (before the sampling change), arm B the build with it. Result "equal" at a margin of 1%
  for decode and prefill rules out a cost of 2% and shows one of 1%; "B slower" opens the search in
  `Sampling::shaped()` and the row hooks before anything else merges.
- **NOT BIGGER:** the unset path touches the decode only (no logits copy when `shaped()` is false), so the workload
  `short` (2 prompts of 2K tokens, 400 decoded) decides it, and `mid` (one 30K prompt, 200 decoded) shows that a long
  prefill costs nothing. Known noise of one paired difference: sd 0.23% decode and 0.09% prefill at 2K, 0.28% and 0.04%
  at 30K (`bench/noise.toml`). With n paired rounds the interval is about +-2*sd/sqrt(n): n = 3 gives +-0.27% decode,
  which decides at the 1% margin, so 3 rounds is the floor and 6 the cap. No separate A/A run: the noise table is the
  A/A record; a borderline result (inside 0.5% to 1%) triggers one.
- **STOP:** ab.py ends when every metric is decided; stop at once if the quiet check says "do not measure" or a
  build starts; cap 6 rounds.
- **Expectation:** B against A within -0.5..+0.5% for decode and prefill (no work on the unset path beyond one branch per
  row). Two series: plain (no drafter, the sampled path) and spec (Ornith with its MTP head, the speculative verify
  path). Model Ornith 1.5 35B A3B Q4_K_M, AMD gfx1200 16 GB, 64 GB RAM.
- **Builds:** A = main at the merge base (4d96634d), B = branch of the change (5b5b09a8), HIP Release, built 2026-12-22.
- **Cost:** about 4 minutes per round and series (server start twice per round); about 25 to 40 minutes in all.

## Result 1: host cost of the added code on the plain path (no card, load independent)

Method: the code the change adds on a request without the fields, compiled as the engine builds it (`-O2 -std=gnu++23`),
in a loop of 20 million verify cycles: one `TentativeTokens` (constructed with `shaped()` false, destroyed) and 8 calls
of `shaped_row` (rows of one verify pass), compiler barriers keep the loop from being removed. Three runs: 9.04, 8.87
and 9.10 ns per cycle; `perf stat -e instructions:u`: 3.28e9 instructions in 2e7 cycles, 164 instructions per cycle
(loop included). The generator adds one `shaped()` test per sampled token on top (`generator.cpp:165`, `:196`).

Against a decode pass of Ornith on this card (about 11 ms per token, 2.2 tokens per pass with the MTP head, so about 24 ms
per verify pass), 9 ns is 4e-7 of a pass: 0.00004%, far below the 0.1% line. Pass: "nothing set costs nothing" on the host. The plain path copies no logits to the host (`shaped()` false), so the
card sees no added work.

Card pair: not run, by decision. A first attempt on 2026-12-24 (14:04 to 14:12) was invalid (load average 14 to 18,
swapping and another job's server beside it; per-round differences from -35% to +26%). The pair would compare main
4d96634d with the branch, which holds 76 commits (9 of them #1639), so it answers a different question than "does the
unset path cost anything". The question is answered by the count above. Rate claims for the plain path are not made.
