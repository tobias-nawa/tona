# Grouped expert GEMMs in the CUDA prefill (#208, step 2 of the cuBLASLt replacement)

## Plan (written before any run)

Question: do the grouped kernels of `kernels/ik_expert_gemm.h` (gate, up and silu in one tile, down with the weighted fixed-point scatter, activation rows read by token index, 32 or 64 tokens per tile, one launch per matrix kind and layer) match the speed of the per-expert path (`run_one_expert`: gather, dequantise to F16, cuBLASLt GEMM per expert, silu, scatter) in the Coder prefill, so that the experts no longer need the library?

Change: `GroupedExperts` (`grouped_experts.{h,cu}`) in `q4_prefill_moe.cu` (the Coder, qwen4exp), `prefill_moe.cu` and `nh_prefill_moe.cu`; switch `TONA_CUDA_OWN_MOE` (1 default, 0 = old path; removed with step 3).

Arms: A = `TONA_CUDA_OWN_MOE=0`, B = `TONA_CUDA_OWN_MOE=1`, both with cuBLASLt present and with the dense matrices on W51's own kernel (`TONA_CUDA_OWN_GEMM=1`), so the difference is the experts alone. Coder IQ1_M, RTX 4090 (VM), `tona-bolt-bench MODEL IDS --prompt N --gen 64 --ctx 18000 --prefill-rounds 1`, N = 4,096 and 16,384, 3 rounds AB/BA, warm (second) prefill counts. Rates named: prefill tok/s.

Expectation: the old path launches about 5 kernels and 3 library calls for each of the 256 experts of each of the 48 layers (of the order of 100,000 launches per chunk of 2,048 tokens) and reads each F16 copy of the weights from memory; the grouped path reads the quantised weights once per tile. Expectation B / A = 1.0 to 1.6 (tolerance: wide, no earlier number for these types; the tile throughput of 36 to 40 TFLOPS of `k_ik_gemm` against the library is unknown on this shape, average 80 entries per expert and 2,560 x 640 matrices). Decision rule: B at least A; a smaller B says by how much and why, then the BM and BN choices are measured (BM 32 / 64 by `TONA_CUDA_MOE_BM`, BN 64 / 128).

Size: 2 prompts x 2 arms x 3 rounds = 12 processes of about 1 to 1.5 minutes = 15 to 20 minutes; the spread of earlier cells is below 1 %, the effect sizes that matter are 3 % and more, so 3 rounds decide. Before: the unit test `test_cuda_ik_expert_gemm` (13 types, BM 32 and 64, gate/up/silu and relu2) must pass.

Then: rule 3 (paired NLL of the prefill, B against A, upper end below 0.01 nats) and the cut-invariance check (prompt cut at two chunk sizes, identical logits under `TONA_DETERMINISTIC=1`).

Prior art (inspiration only, nothing taken): grouped GEMM for mixture-of-experts with one launch over all expert tiles (the MegaBlocks idea of block-sparse grouped matrix products, arXiv 2211.15841; llama.cpp's `mul_mat_id` grouping of tokens by expert); fused gate/up with the activation in the epilogue as in common MoE kernels. What we do differently: the tile is our own `ik_gemm` tile that decodes quantised weights in the main loop into F16 shared memory, gate and up rows are interleaved in one 64-row tile so a thread holds both accumulators and no F32 matrix goes through memory, the down epilogue adds in fixed point so the result does not depend on residency or expert order.

## Result 1: A/B with the library present (RTX 4090, Coder IQ1_M, warm prefill tok/s)

Test conditions: `tools/hw_report.py` and `tools/quiet_check.py` before and after (quiet check ok before; machine: i7-14700KF, 49 GiB, RTX 4090 24 GiB, driver 580.95.05, CUDA 13.0, no TONA_* set beyond the arm switch; the dense matrices run on the own kernel, `TONA_CUDA_OWN_GEMM=1`). `tona-bolt-bench MODEL IDS --prompt N --gen 16 --ctx 18000 --prefill-rounds 1`, round 1 (warm), AB/BA by round.

| Prompt | A: per-expert, library (OWN_MOE=0) | B: grouped (OWN_MOE=1) | B / A |
|---|---|---|---|
| 4,096 | 536, 634, 633 | 1,877, 1,876, 1,875 | 3.0 |
| 16,384 | 601, 534, 601 | 1,605, 1,304, 1,519 | 2.5 |

The spread of B at 16K (1,304 to 1,605) is wider than at 4K (0.1 %); not yet explained (expert misses are computed on the CPU, so CPU load of the host is one candidate). The first-logits hashes of A and B differ (the sum order of the experts differs); within one arm they repeat in every round.

## Result 2: the library reference, tile height, decode share (RTX 4090, Coder, 4,096 tokens, warm prefill tok/s)

Arms: C = `TONA_CUDA_OWN_MOE=0 TONA_CUDA_OWN_GEMM=0` (dense and experts through the library, the path of main), B = grouped experts. The earlier A (experts through the library, dense on the own kernel) is slow (about 600 tok/s) because the own dense kernel also runs in the tiny per-expert calls; C is the relevant baseline.

| Arm | tok/s (3 rounds) |
|---|---|
| C | 1,447 / 1,450 / 1,448 |
| B, one warp per output, BM 32 | 1,914 / 1,903 / 1,911 |
| B, BM 64 | 2,004 / 2,006 / 2,014 |
| B, automatic (BM 64 from 48 entries per expert, then 32) | 1,936 / 1,943 / 1,937; B / C about 1.34 |

The tile in this form (one warp sums an output, the K chunks in order) gives bit-identical results for BM 32 and BM 64 (`test_cuda_ik_expert_gemm`, 13 types), so the tile height chosen from the entries per expert cannot change a token's result (cut invariance by construction). An earlier variant with a four-warp K split for the 64-row tile ran at 1,390 tok/s (a 4-row-tile accumulator of 128 registers); it was dropped.

Decode share (`bench_ikx_decode`: gate, up and silu for 20,480 entries over 256 experts, 2,560 x 640, BM 64; the second figure replaces the weight load and decode by constants):

| Type | with decode | without | decode and load share |
|---|---|---|---|
| IQ2_S | 72.2 TFLOPS | 95.3 | 24 % |
| IQ3_S | 71.1 | 95.3 | 25 % |
| IQ3_XXS | 74.8 | 98.7 | 24 % |
| IQ4_NL | 78.3 | 98.7 | 21 % |
| Q2_0 | 81.0 | 97.8 | 17 % |
| IQ4_XS | 78.5 | 98.6 | 20 % |

The expert kernels take about 2.8 ms per layer and 2,048 tokens, so about 13 % of the prefill; a halved decode share would give about 3 % of the whole.

## Finding: spread at 16K comes from the first warm round, not from the length (arm C, three processes per length, rounds r0 cold, r1 and r2 warm)

| Prompt | r1 / r2 tok/s per process | major faults / pages read per process |
|---|---|---|
| 4,096 | 1,465 / 1,465; 1,452 / 1,451; 1,459 / 1,458 | 7,000 to 58,000 / 9 to 25 GB |
| 8,192 | 1,379 / 1,379; 1,376 / 1,376; 1,367 / 1,368 | 75,000 to 79,000 / 23 to 36 GB |
| 16,384 | 834 / 1,294; 1,299 / 1,301; 1,300 / 1,302 | 110,000 to 126,000 / 37 to 40 GB |
| 32,768 | 1,164 / 1,181; 1,178 / 1,175; 1,182 / 1,180 | 117,000 to 122,000 / 37 to 39 GB |

Arm B at 16,384: 1,735 / 1,734; 1,593 / 1,734 (third process pending). Measured: within a process r1 and r2 agree to 0.1 % except in the processes with a slow r1 (834 and 1,593), whose r2 is back at the steady value; r2 over processes varies by 0.6 % (16K, C) and 0.4 % (32K, C). The outlier is a property of the round after the cold one, it does not grow with the length (none at 4K, 8K, 32K in 9 of 9 processes). Related, measured: the model file (55 GB) does not fit the page cache (22 to 23 GB held, 49 GB RAM), every process reads 37 to 40 GB of pages from disk and takes 110,000 to 126,000 major faults at 16K and above. Unchecked: which pages of which experts were in the cache at the start of the slow round; the VRAM expert-cache content at the start of r1 against r2. Method fix: `--prefill-rounds 2` and the last round counts.

## Time split of the warm prefill (nsys, CUDA trace, warm round r1, RTX 4090, Coder; own count of kernel time by name family)

Arm B (grouped experts, own dense kernel), 4,096 tokens, two runs (2.051 s and 2.028 s windows):

| Family | ms | launches |
|---|---|---|
| experts (grouped) | 449 | 3,344 |
| dense (own GEMM) | 297 | 1,188 |
| attention | 199 | 312 |
| other kernels | 120 | 2,900 |
| DeltaNet | 114 | 710 |
| library GEMM (router, small matrices) | 57 | 1,711 |
| dequant | 17 | 1,711 |

Kernel union busy 1,252 to 1,256 ms of 2,028 to 2,051 ms (idle 38 to 39 %). Host-to-device copies: 36,000 copies, 23.5 GB, 1.09 to 1.11 s of copy time (the experts that are not in VRAM, streamed in batches of 8). Arm C (library): library GEMM 795 ms, other 469 ms (218,000 launches), dequant 457 ms, attention 199, DeltaNet 115; busy 2,035 ms of 2,913 ms (idle 30 %); copies 23.6 GB.

16,384 tokens, arm B, two runs of the same binary: both have the same kernel time (6,295 and 6,293 ms busy: attention 2,009, experts 1,825, dense 1,204, other 487, DeltaNet 469) and the same 96.6 GB of copies (4.5 s copy time), but windows of 9.52 s (1,720 tok/s) and 14.56 s (1,125 tok/s): idle 34 % against 57 %. The slow round is host-side waiting with the GPU idle, not slower kernels or slower copies. This is consistent with the page-cache finding above (the staged host experts are read from the mmap-ed file; 55 GB model, 22 GB page cache); the stall itself (page faults inside the staging copies) was not isolated (unchecked).

Consequence for the kernel work: at 4,096 tokens the experts are 22 % of the window and 36 % of the busy kernel time; the window is 39 % idle waiting for the host-expert copies (23.5 GB per prefill at about 21 GB/s). A faster expert kernel gains at most its share of the busy time; the copies (fewer bytes per token with a wider chunk, which W51's chunk-width runs address, or a better resident set) bound the rest.

## Stage batch (streamed experts per grouped call), Coder, `--prefill-rounds 2`, r2 tok/s, two processes each

| Batch | 4,096 tokens | 16,384 tokens |
|---|---|---|
| 8 | 2,005, 2,001 | 1,738, 1,739 |
| 16 | 2,088, 2,086 | 1,786, 1,790 |
| 32 | 2,038, 2,053 | 1,763 (one process) |

A batch of 16 gives +4.2 % at 4K and +2.8 % at 16K over 8 (a grouped call over 8 experts has too few tiles for the SMs); 32 is lower than 16. Default now 16 (`TONA_CUDA_STAGE_BATCH`); the staging buffers (2 x 16 experts) are part of the workspace plan (`bind_workspace`). Round r1 after the cold round is again the slow one in several processes (1,097 to 1,278 tok/s at 16K), r2 is stable.

## Rule 3, grouped experts (B) against the library path (C), teacher-forced after the prefill (RTX 4090, Coder)

`tona-bolt-bench --prompt N --gen 8000 --nll-out`, paired -log p of the next token for 8,000 steps after a prefill of N tokens (the decode steps read the state the prefill left), arm C = `TONA_CUDA_OWN_MOE=0 TONA_CUDA_OWN_GEMM=0`, arm B = grouped experts. The two texts: repository code (`ids_coder`) and prose (`ids`).

| Prompt | Text | mean dNLL (B - C) | upper 95 % | sd of the pairs | mean abs |
|---|---|---|---|---|---|
| 4,096 | prose | +0.00274 | +0.00655 | 0.174 | 0.115 |
| 4,096 | code | -0.00091 | +0.00325 | 0.190 | 0.087 |
| 16,384 | prose | +0.00128 | +0.00611 | 0.221 | 0.138 |
| 16,384 | code | -0.00188 | +0.00221 | 0.187 | 0.094 |

All upper bounds are below 0.01 nats. A first run with 2,000 steps had upper bounds of +0.0106 and +0.0107 on the prose text with means of +0.004 and +0.002; the width of the interval at that size (sd 0.17 to 0.22) was the cause, the means did not move. Not measured: top-1 agreement of the tokens (the tool writes only -log p).

Cut invariance: by construction (an output is summed by one warp, K chunks in order; BM 32 and 64 are bit-identical in `test_cuda_ik_expert_gemm`); the chunk cut moves the entries per expert and with it BM, never a sum. The expert accumulator is fixed point (int64 atomics), so the order of the experts and their residency (VRAM slot or staged) do not change a result. Not run: a prompt cut at two chunk sizes under `TONA_DETERMINISTIC=1` on the full engine.

Final state (stage batch 16, BM 64 from 32 entries per expert): 4,096 tokens, `--prefill-rounds 2`, r2: 2,082 and 2,074 tok/s against C 1,450 (about +43 %).
