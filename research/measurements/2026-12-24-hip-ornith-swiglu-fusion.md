# HIP prefill: SwiGLU in the gate and up GEMM of the experts (Ornith, Q4_K)

## Plan

Written after the benchmark and after the bit-proof runs (4K and 32K), before the timing runs (ABBA at 32K, pair at 128K).
The expectation below was sent to the coordinator after the benchmark and before the engine was built; the bit-proof results
are in the Results section and were known when this file was written.

Question: does a gate and up GEMM whose epilogue applies the SwiGLU and writes f16 (no f32 `G` and `U`, no separate SwiGLU
stage) give the same bits as the three stages and a shorter prefill, and what does it free in VRAM?

- Basis: `2026-12-24-hip-ornith-prefill-stages.md` (gate/up 985 ms and SwiGLU about 170 ms of 7,650 ms at 32K; 3,771 and
  680 ms of 52,300 ms at 128K) and the benchmark `bench/micro/gemm_gu_fused.hip`.
- Kernel: `k_gemm_q4k_gu<TT>` (`engine/backends/hip/kernels/gemm/gemm_q4k_gu_dev.h`), tile TT tokens (64 or 128) x 64
  columns of both matrices; per 16 columns the weight tile holds 16 gate rows, then 16 up rows, so the gate and the up value
  of one (token, column) sit in the same lane. The loop is the Q4_K loop of `gemm_q4k_dev.h`; every output sums K in the
  same order, so the result is expected bit-identical to the separate stages. Only Q4_K gate and up on RDNA4
  (`gemm_q_gu_ok`); every other type and device keeps the old path.
- Registers: the cap that lets two workgroups share a compute unit (`vgpr_budget.h`). Without it the benchmark kernel took
  195 VGPRs (occupancy 7, one workgroup per CU) and saved 7% instead of 14%.
- Expectation: the three stages together 14% shorter (benchmark: 13 to 17% over four token mixes, 64 experts); on the whole
  pass 14% of (gate/up + SwiGLU) = 2.1% at 32K (range 1.5 to 2.7%) and 1.2% at 128K (0.9 to 1.5%); the buffers `G` and `U`
  (32,768 bytes per token, 21.3% of the MoE phase of 153,700 bytes per token) leave the workspace.
- Stop rules: any difference in a residual hash stops the work; a slower prefill at any length drops the change.
- Active tooling: `TONA_DETERMINISTIC=1`; `TONA_PF_HASH=1` for the bit proof (FNV-1a of the residual after every layer of every
  chunk); arm A was the same build with an internal switch that selected the separate stages (the switch is not in the commit; the A side is reproducible with the parent commit), arm B is the fused path; fresh server per
  run; `TONA_LOOKBACK=off`, `TONA_SEQS=1`.

## Results

Benchmark (`bench/micro/gemm_gu_fused.hip`, calls `gemm_q_gu` and the separate stages of the engine; 64 experts, median of 15,
two processes): output identical to gate GEMM, up GEMM and `k_swiglu16` for 960, 240, 60 tokens per expert and a ragged mix
of 1 to 1,500. The three stages took 7.88 and 7.89 ms at 960 tokens, the fused kernel 6.76 and 6.82 ms (14.2% and 13.5% less);
240 tokens 17.2 and 16.3%; ragged 12.5 and 13.1%; 60 tokens 11.8 and 11.6%. (A first standalone copy of the kernel gave 13.4
to 16.9%; with 195 registers instead of the cap it gave only 7%.)

Unit test `test_gpu_gemm_q_gu`: 0 values differ for token counts 1 to 960 (tiles of 64 and 128, partial last tiles), 200
columns (partial last column tile) and K of 256, 512 and 2,048.

Bit proof on the engine (Ornith Q4_K_M, `TONA_DETERMINISTIC=1`, `TONA_PF_HASH=1`, one fresh server per arm):

| Prompt tokens | Hashes compared (layers x chunks) | Equal | Answer (16 tokens) |
|---|---|---|---|
| 3,747 | 80 | all | equal |
| 32,529 | 280 | all | equal |

Time (prompt time of one cold request, no hashing, fresh server per run, quiet window reserved on the machine):

| Length | Arm A (separate stages) | Arm B (fused) | B vs A |
|---|---|---|---|
| 32K, ABBA | 8,039 and 8,044 ms | 7,833 and 7,832 ms | -2.6% (spread within an arm 0.06%, within B 0.01%) |
| 128K, one pair | 54,326 ms | 53,114 ms | -2.2% |

Both are prefill times of the whole request (decode labels do not apply: 16 answer tokens, not timed). The result is inside
the expectation at 32K (2.1%, range 1.5 to 2.7%) and above it at 128K (1.2%, range 0.9 to 1.5%); the 128K row is one pair
and is not a claim beyond "faster". Decode is not touched by this change.

Memory (from the server logs and the carve arithmetic):

- `G` and `U` are 32,768 bytes per token (4 bytes x 8 experts x 512 columns x 2), 21.3% of the 153,700 bytes per token of
  the MoE phase, which is the largest phase of the workspace. At the build chunk of 2,048 tokens that is 67.1 MB of own VRAM, at
  the layered chunk of 6,144 tokens 201.3 MB of borrowed memory.
- Own memory: at a context of 12,288 the server holds 143 instead of 142 expert slots per layer (VRAM 13.51 against 13.50 GB)
  and gives up 55 instead of 68 extra slots for the chunk-by-chunk prefill of a short prompt. One expert slot is 2.04 MB
  (Q4_K gate and up of 512 rows and Q6_K down of 2,048 rows); the 67.1 MB equal 32.9 expert slots or, at 11.5 KB of int8 KV per
  token (0.47 GB for 40,960 positions), 5,850 more tokens of context.
- Borrowed memory: the loan limit of the layered plan (borrowed tail layers of the expert cache) rose from 4,685 to 4,724 MB
  at the 128K context and stayed at 5,257 MB at 32K. One layer holds 147 slots, 300 MB; 201 MB is 0.67 layer, so the plan
  empties and refills between 0 and 1 layer fewer, 0.67 on average, as the arena shrinks.

Other models on this path: only models whose gate and up are Q4_K on every MoE layer take it, and only where the
architecture sets `PfDims::gu_fused` (Ornith, `qwen35moe`). Models with other quantization types (the Coder IQ1_M, Bolt
NVFP4 and IQ2_XXS, Inkling IQ types) and other devices keep the separate stages bit for bit: `gemm_q_gu_ok` is false, the
carve is unchanged. Their own steps would be a fused kernel per type, added to `gemm_q_gu`.

## Test conditions

CPU Ryzen 9 9950X, GPU RX 9060 XT (gfx1200, 15.9 GiB), 60.5 GiB RAM, kernel 7.3.4, hip 7.16.26385-0000000, build of this
branch (arm A with the internal switch described in the plan, arm B the committed code). Quiet check before and after each group of runs: warning, 1.65
GiB of VRAM held by others (desktop); after the 32K ABBA also a note of two pages swapped in one second. No other `TONA_*` set
beyond those named above.
