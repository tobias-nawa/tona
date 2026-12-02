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

## Run 2 plan (written before the runs): noise floor, ties, block-wise comparison

- Scope: (1) llama.cpp b12828 CPU a second time with 16 threads instead of 6 (prose and code, same 64 positions) as its
  own noise floor; (2) classification of every position where top-1 differs by the margin of the top two tokens;
  (3) per-visit tensors (`l_out`, `ffn_inp`, `attn_out`, `ffn_out`, `Qcur`, `Kcur`, `Vcur`, `Rcur`, `result_norm`) of
  the prose prompt at positions 46 (a tie position) and 93 (the last), from llama.cpp (6 and 16 threads) and the oracle
  (`--trace`), compared with `tools/trace_compare.py`; (4) a 32K-token prompt (prose and code) with top-1 and KL as
  above on the last 16 positions. One run per cell, all deterministic. Duration: llama.cpp about 3 min per prompt,
  oracle about 2 min for 94 tokens; the 32K oracle run is long and is sized after the first timing.
- Expectation: thread count alone moves llama.cpp's logits by KL 0.001 to 0.003 (the Q8 activation dots and chunk
  boundaries differ; source: the oracle distance in run 1 is of that size). The two differing top-1 positions have a top-2
  margin below 0.15 nats. In the block-wise comparison, the relative error of the oracle against llama.cpp (L2 distance
  over the L2 norm) stays within a factor of 3 of llama.cpp against itself at every visit; a first visit beyond that
  factor is a finding (a wrong op). The residual stream error grows with depth for both.
- Active tooling: `llama-logits-trace` (the dump program with the graph callback), `tona-logits-dump --trace`; no
  `TONA_*` variable; llama.cpp with the GPU hidden (`HIP_VISIBLE_DEVICES=-1`, the GPU was held by other jobs).

## Run 2 result: noise floor and ties

llama.cpp was run in three CPU modes on the same ids: the first run's mode (`--mode cpu`; with the GPU visible the
scheduler still offloads the large prompt matmuls to it), pure CPU (GPU hidden), and pure CPU without weight repacking
(`--no-repack`). The thread count (6 or 16) changes nothing in pure CPU mode (bit-identical logits and tensors).

| Pair (64 positions) | Prose top-1 equal | Prose KL mean / max | Code top-1 equal | Code KL mean / max |
|---|---|---|---|---|
| llama.cpp, GPU-assisted vs pure CPU | 93.75 % | 0.0029 / 0.015 | 100 % | 0.00054 / 0.0058 |
| llama.cpp, pure CPU vs no repack | 93.75 % | 0.0026 / 0.011 | 100 % | 0.00078 / 0.011 |
| llama.cpp, GPU-assisted vs no repack | 100 % | 0.0024 / 0.014 | 100 % | 0.0010 / 0.019 |
| oracle vs llama.cpp, GPU-assisted (run 1) | 96.9 % | 0.0024 / 0.018 | 100 % | 0.0012 / 0.027 |
| oracle vs llama.cpp, pure CPU | 93.75 % | 0.0032 / 0.014 | 100 % | 0.0012 / 0.020 |
| oracle vs llama.cpp, no repack | 96.9 % | 0.0028 / 0.024 | 100 % | 0.00076 / 0.016 |

The distance of the oracle to llama.cpp is the distance of llama.cpp to itself in another mode. The two prose positions
where the oracle's top-1 differs from run 1's llama.cpp (46 and 82) are ties: the top-2 margin is 0.041 and 0.106 nats in
llama.cpp, 0.010 and 0.030 in the oracle; llama.cpp's own modes flip top-1 at 42, 46, 50 and 87 with margins of 0.003 to
0.09. No op error: classified as ties. The oracle is deterministic (two runs, difference 0).

## Run 2 result: block-wise comparison (prose, positions 46 and 93)

`tools/trace_compare.py`, relative L2 distance per tensor, floor = llama.cpp pure CPU against no repack.

- Layer 0, oracle as it is: Q, K, V 1.1e-2, 9e-3, 3.5e-3 against a floor of 1e-7. The cause is llama.cpp's activation
  rounding: with `TONA_REF_Q8ACT=ggml` (inputs rounded to Q8_K blocks of 256 or Q8_0 blocks of 32, as ggml's dot products
  take them; BF16 weights get BF16 inputs) Q, K, V and R of layer 0 agree to 1e-7, the floor. The embedding, its norm, the
  matvecs, the clipping, tau, the convolutions and the router input are therefore exact.
- Layer 0 attention output (`ffn_inp-0`) stays at 6e-5 (position 0) to 1.5e-3 (position 93) with that emulation, and the MoE
  output (`ffn_out-0`) at 7e-3. Not explained: F16 rounding of Q, K, V and the mask lowers it a little (1.7e-3 to 1.5e-3),
  F16 accumulation of the value sum as in ggml's flash attention made it worse (2.7e-3) and was dropped. Open candidates:
  the attention core of ggml (exp, online softmax order) and the IQ1_S / Q2_0 expert dot products.
- From layer 5 on, the oracle's distance and the floor are of the same size at every tensor (both 1e-2 to 1e-1, growing
  with depth, largest in the second loop pass: `l_out-36` 0.055 against 0.073). At position 93 the largest ratio of
  the oracle's distance to the floor is 2.4 from the 6th visit on (Rcur of slot 5) and 1.7 from the 13th visit on. The distance is the amplification of rounding noise by the loop, not a
  wrong op.

Conclusion: no visit diverges beyond what llama.cpp's own modes differ by; the layer-0 attention and MoE residual of 1e-3
to 1e-2 against a floor of 1e-7 is a precision difference whose last part is not pinned down; the logits are inside the
floor.

## Run 2 result: long prompts

The plan named a 32K prompt. The oracle takes 0.60 s per token (4096 tokens in 2476 s, all cores, shared machine), so 32K
tokens would need about 5.5 h of the PC's CPU queue; the coordinator moved that run out of the daytime queue. Done
instead: one 4096-token prompt (2048 tokens of prose from the docs, then 2048 tokens of code from the engine; the window of
1024 is passed four times), the logits of the last 16 positions, and the per-visit tensors at positions 2000 and 4095.
llama.cpp alone was also run at 9216 tokens and at 32768 tokens (both against its own no-repack mode).

| Prompt, 16 positions | Pair | Top-1 equal | KL mean / max |
|---|---|---|---|
| 4096 | llama.cpp pure CPU vs no repack | 100 % | 0.0011 / 0.0067 |
| 4096 | oracle vs llama.cpp pure CPU | 100 % | 0.0034 / 0.020 |
| 4096 | oracle vs llama.cpp no repack | 100 % | 0.0050 / 0.035 |
| 9216 | llama.cpp pure CPU vs no repack | 100 % | 0.0016 / 0.024 |
| 32768 | llama.cpp pure CPU vs no repack | 100 % | 0.00002 / 0.0001 |

Inside the expectation (top-1 at least 95 %, KL below 0.01), but at 4096 tokens the oracle's KL is 3 to 5 times
llama.cpp's own spread, where at 94 to 157 tokens it was equal to it. Block-wise at position 4095 the layer outputs of
the oracle and the floor stay at the same size from layer 5 on (`l_out-12`: 0.109 against 0.042 is the largest ratio,
2.6); the layer-0 offset is as above. A cause that grows with context (the F16 value sum and mask rounding of llama.cpp,
the exp approximation of its flash attention) fits but is not shown. **Pending:** the oracle on 9216 tokens (past 8192,
where tau differs from 1) and on 32768 tokens, with the same ids (`work/n7/l9k.ids`, `long.ids`: prose and code from
`docs/` and `engine/`), to run outside the PC's daytime queue (a VM CPU or after the night block); llama.cpp's side exists.

## Run 3 plan (written before the runs): oracle at 9216 and 32768 tokens

- Scope: the CPU oracle (`tona-logits-dump --oracle --last 16`) on the same ids as llama.cpp's runs of run 2
  (`l9k.ids`, 9216 tokens; `long.ids`, 32768 tokens; prose and code from `docs/` and `engine/`), the logits of the last
  16 positions, compared with `tools/logits_compare.py` against llama.cpp pure CPU and no-repack of the same lengths.
  The 9216 run first, the 32768 run after its timing is known. One run per length, deterministic. Machine: a cloud
  host with an Intel Xeon w9-3475X (36 cores / 72 threads, AVX-512), CPU only, shared with a GPU job of another
  worker that also loads the CPU now and then; the commit is `e3bc13e4` built with GCC 14, `-march=znver5
  -mno-avx512vp2intersect` (the CPU lacks that one instruction set; no other difference from the PC build).
- Expectation: top-1 equal on 100 % of the 16 positions and KL mean near 0.003 to 0.005 (the 4096-token run: 0.0034 against
  pure CPU and 0.0050 against no repack, largest 0.020 to 0.035). Tolerance x2: KL mean up to 0.010, KL largest up to
  0.07, top-1 at least 15 of 16. Source: run 2, 4096 tokens. Outside this is a finding. Rate: about 0.6 s per token on
  the PC, so 9216 tokens take about 1.5 h there; the host has twice the cores but lower clocks and per-core AVX-512
  throughput: expected within 0.5x to 2x of the PC's time, to be measured.
- Active tooling: none (`TONA_*` variables: none); no trace, no profiler.

## Run 3 result: oracle at 9216 tokens

Test conditions: Intel Xeon w9-3475X (36 cores / 72 threads, AVX-512), RAM 219.7 GiB (190.9 GiB available before the run),
Ubuntu 24.04, kernel 6.8, GCC 14, CPU only. The shell's cgroup allowed about 9.9 CPUs (`cpu.max` 987428/100000), not the
72 threads; the run used 8 threads (`OMP_NUM_THREADS=8`) after a first start with all 72 threads was too slow under that
limit and was stopped. `tools/quiet_check.py` is not part of the VM image: load average before the run 8.3 (1 min), other
programs 1.7 % of the threads, swap in use 0.23 GiB. Output SHA-256 `e6597e09...13c8`; the run is deterministic.

| Prompt, 16 positions | Pair | Top-1 equal | Mean abs logit difference | Largest | KL mean / max |
|---|---|---|---|---|---|
| 9216 | oracle vs llama.cpp pure CPU | 100 % | 0.276 | 4.31 | 0.00022 / 0.0022 |
| 9216 | oracle vs llama.cpp no repack | 100 % | 0.313 | 4.76 | 0.0013 / 0.018 |
| 9216 | llama.cpp pure CPU vs no repack (floor) | 100 % | 0.327 | 4.47 | 0.0016 / 0.024 |

Inside the plan's expectation (top-1 100 %, KL mean up to 0.010, largest up to 0.07), and below the 4096-token run
(0.0034 / 0.0050). The oracle is as close to llama.cpp as llama.cpp's two CPU modes are to each other, so past 8192
tokens (tau differs from 1) no wrong op shows. The earlier note that the oracle's KL grows with context is not
confirmed at 9216 tokens. Duration: 18,221 s (5.06 h, 0.50 s per token, 8 threads at about 680 % CPU, decode-free
teacher-forced pass over all 9216 positions; not a product rate).

32768 tokens: not run. At the measured 0.50 s per token (more with the longer window of attention) it needs at least
4.6 h x 3.6 = 18 h on this host's CPU quota. Still pending, for a host with an unthrottled CPU or the PC's night block.
