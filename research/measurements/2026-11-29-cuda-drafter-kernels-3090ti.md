# CUDA drafter and wide-verify kernels: Bolt 74B-A9B, RTX 3090 Ti (2026-11-29)

Plan first, results below. The VM is a shared cloud host (one tenant slot, other tenants on the machine unknown).
Builds: base `23a74b54` (`feat/cuda`), new `bf6ba96a` (kernels) and the cost-table commit after it (named in section 4);
every number names its build. All speed numbers come from clean checkouts of these commits on the VM.

## Plan

**Question.** The second LiLiCorr round left code 2K at +3 % over plain: the drafter took 8.3 ms and the verify pass
at width 8 took 29 ms against 11 ms at width 1, because the matvecs at 2 to 8 rows re-read the weights per row
([2026-11-29-cuda-lilicorr-3090ti-2](2026-11-29-cuda-lilicorr-3090ti-2.md), section 2). Do kernels that read the
weights once for all rows, a split-K scorer and a faster drafter attention bring the drafter to 4 ms, the width-8
verify to 18 ms and code 2K to +15 % over plain, without changing a single token?

**Decision per result.** Tokens differ from base (plain) or between plain and dflash: fix before any number, nothing
ships. A width slower than base in `tona-bolt-bench`: that kernel choice is reverted for that width. A workload below
plain with dflash: the gate and cost table are wrong, fix before merge.

**Scope.**
1. Correctness on `bf6ba96a`: `test_cuda_matvec` (every new kernel and `launch_matvec` against the replaced kernels, bit
   for bit, NB = 1..8, Bolt shapes), `test_cuda_lilicorr`; `tona-check --widths 42 --ref 4` with `TONA_DETERMINISTIC=1`
   on Ornith 35B Q4_K_M and Bolt; `tona-bolt-bench --check-widths 2..8`; output SHA of base plain, new plain and new
   dflash on 5 prompts (47 to 14,511 tokens); `TONA_LILICORR_CHECK=1` mismatch lines.
2. Drafter stages (`TONA_DRAFT_PROF=1` wall per draft, `=2` ungraphed stages), base and new, code 2K, 2 requests.
3. Verify cost per width: `TONA_DRAFT_WIDTH=k` (k = 1..7), `TONA_DRAFT_LOG`, code 2K, 2 requests, base and new; the new
   numbers replace the resident cost table (`cuda_pass_costs_nemotron_h`).
4. Speed matrix: Bolt, `tona-server`, `--ctx 20000`, `TONA_SEQS=1`, B=1, temperature 0, 256 decode tokens, the six
   workloads of the earlier rounds (code, prose, code 2K, prose 2K, code 16K, prose 16K), 3 requests per cell and
   server start, 2 starts per arm in opposite order: 6 runs per cell. Arms: base plain, base dflash, new plain, new
   dflash (gate on, the default). About 45 min.
5. `tona-bolt-bench` pass time at widths 1 to 8, `TONA_CUDA_WIDE_MV=0` against `1` in the same build, 2 rounds.

**Expectation.** Source: `tona-bolt-bench` in rsync mode during development (not published numbers), and the cycle
model of round 2 (cycle = drafter + verify + ~2 ms).
- Pass time, new against old kernels: width 1 -3 % (experts 4 rows per warp), widths 2 to 4 -5 to -11 %, width 8 -10 %
  (about 30 against 33.4 ms). Tolerance +-3 points. Width 8 at 18 ms is not expected: the routed experts (9.8 ms of
  24.6 ms GPU time at width 8) read 9 x 8 distinct experts per pass.
- Drafter: 5.2 ms wall per draft (8.3 before), 3.9 ms GPU time of the block. Tolerance +-0.5 ms.
- Plain decode +2 to +4 %. dflash against plain: code 2K +15 to +22 % (cycle 26 -> 22 ms), prose 2K +30 to +40 %,
  short prompts and 16K +15 to +20 % above the round-2 gains. Tolerance +-5 points.
- Tokens: identical in every check.

**Active tooling.** `TONA_DRAFT_PROF=1/2`, `TONA_DRAFT_WIDTH`, `TONA_DRAFT_LOG`, `TONA_DETERMINISTIC=1`,
`TONA_LILICORR_CHECK=1`, `TONA_DRAFT_GATE=0` only in their steps (1 to 3, 5); none in the speed matrix (step 4).
`TONA_BACKEND=cuda`, `CUDA_VISIBLE_DEVICES=0` everywhere. Clocks and throttle reasons are sampled with the GPU
management tool every 0.5 s in step 5. Nsight Compute (`ncu`) does not run on this VM (no permission for the
performance counters, `ERR_NVGPUCTRPERM`): the profiles are Nsight Systems kernel traces and timing experiments.

## Prior art

- llama.cpp: [#26079](https://github.com/ggml-org/llama.cpp/pull/26079) (merged) moves the switch from the matvec
  (mmvq) to the Tensor-Core MMQ path from a fixed 8 columns to per-GPU thresholds of 4 to 8: the same symptom as
  here, the per-column cost of a matvec grows and Tensor Cores win near 8 columns. MoE (`MUL_MAT_ID`) stayed on the
  old path. [#21074](https://github.com/ggml-org/llama.cpp/pull/21074) (merged): NVFP4 MMQ through the Q8_0 int8 path;
  its `get_int_from_table_16` byte-permute decode is the model for `lut16x8_s8`. [#19769](https://github.com/ggml-org/llama.cpp/pull/19769):
  the NVFP4 type. Yardstick build b11876.
- Marlin ([arXiv 2408.11743](https://arxiv.org/abs/2408.11743)): int4 weights streamed once through a cp.async
  pipeline into `mma.sync`, near-ideal speedup up to batch 16 to 32; vLLM's FP4 Marlin runs on sm_80 and up
  ([#30906](https://github.com/vllm-project/vllm/pull/30906), closed, reports W4A16 above W4A4 for MoE). Machete is
  Hopper only; nothing found for SGLang FP4 on Ampere.
- FlashDecoding++ ([arXiv 2311.01282](https://arxiv.org/abs/2311.01282)): flat GEMM pads M to 8 (the native mma N)
  instead of 64, with double buffering. LiquidGEMM ([arXiv 2509.01229](https://arxiv.org/abs/2509.01229)): dequant
  on CUDA cores is the bottleneck of W4A8. ML-SpecQD ([arXiv 2503.13565](https://arxiv.org/abs/2503.13565)): an MXFP4
  microkernel for N <= 8 draft verification (CPU). "Lossless but Not Free"
  ([arXiv 2607.17283](https://arxiv.org/abs/2607.17283)): quantized matvecs re-read weights per position below the
  batch threshold, so verification is not cheap.
- Megakernels: MPK / Mirage ([arXiv 2512.22219](https://arxiv.org/abs/2512.22219)); not taken here, the drafter
  block already runs as one CUDA graph.

What is new here: every kernel keeps the reduction order of the one-row kernel (the per-lane fmaf chain and the
butterfly of `reduce_lanes<L>`), so pass widths 1 to 8 stay bit-identical and the choice per width is free. The int8
dots of `mma.sync` are exact, so Tensor Cores do not break it.

## Test conditions

Shared cloud VM, RTX 3090 Ti 24 GB (sm_86), see `hw_report` below. The board runs at a 280 W power limit (default
450 W): under the decode load the SM clock drops from 2040 MHz (mean 1658 MHz over the speed matrix) with the
throttle reason `SwPowerCap`, so equal runs differ by a few percent. Every comparison below has its arms interleaved in time.

## 1. Correctness (`bf6ba96a`)

| Check | Result |
|---|---|
| `test_cuda_matvec`: Tensor-Core, R-rows and `launch_matvec` against the replaced kernels, NB = 1..8, NVFP4 / Q8_0 / IQ2_XXS / BF16 shapes of Bolt and the drafter, IQ2_XXS experts with 1/2/4/8 rows per warp, signs from ALU against the table (all 128 codes), `lut16x8_s8` against `lut16_s8` (2^20 words) | ok, 0 values differ |
| `test_cuda_lilicorr` | ok |
| `tona-check --widths 42 --ref 4`, `TONA_DETERMINISTIC=1`, Ornith 35B Q4_K_M | top-1 equal 4 of 4, 105 rows, **0 not bit-identical** |
| same, Bolt | top-1 equal 4 of 4, 105 rows, **0 not bit-identical** |
| SHA of 256 tokens, 5 prompts (47 to 14,511 tokens), `TONA_DETERMINISTIC=1`: base plain, new plain, new dflash, new dflash with `TONA_LILICORR_CHECK=1` | all equal (5 of 5 in every arm) |
| `TONA_LILICORR_CHECK=1` mismatch lines | 0 |

The kernels change no token: new plain gives the base SHAs, so the scorer split-K and the drafter attention (both
change the drafter's float sums) only move draft quality, which the verify pass corrects.

## 2. Drafter (code 2K, no gate, 2 requests per arm)

Wall time per draft (`TONA_DRAFT_PROF=1`, mean of 32 drafts, 5 windows): base 7.97 to 9.98 ms (mean 8.84), new
**4.74 to 5.32 ms (mean 5.09)**: -42 %. Target 4 ms: not met.

Stages (`TONA_DRAFT_PROF=2`, ungraphed, first window, ms per draft):

| Stage | base | new |
|---|---|---|
| 5 layers, attention half (each) | 0.55 | 0.29 |
| 5 layers, FFN half (each) | 0.31 | 0.23 |
| head norm and LM head (Q8_0, 131,072 x 4096, 570 MB) | 0.87 | 0.64 |
| anchor and candidate top-K | 0.16 | 0.15 |
| scorer features and combine | 0.83 | 0.23 |
| scorer, 2 layers | 0.80 | 0.37 |
| scorer scores | 0.42 | 0.13 |
| sum | 7.38 | 4.12 |

Where it comes from: the layers' NVFP4 gate/up/down and BF16 q/k/v/o run on the wide kernels; the window
attention (one warp per KV cell with 2-byte V loads before) reads K with 8 lanes per cell and V with one warp per
cell row; the LiLiCorr linear layers (32 blocks for a 1024-output layer) split K to about 256 blocks. The LM head
now streams at about 890 GB/s (570 MB in 0.64 ms): it is at the bandwidth floor, and with the 1.1 GB of drafter
weights the floor of a draft is about 1.2 ms. What is left above 4 ms: the five layer pairs (2.6 ms, NVFP4 at
410 to 450 GB/s on Tensor Cores at 8 rows, section 6) and about 1 ms of host time per draft (embedding upload, graph launch,
sync, result copy) between wall (5.1) and the GPU stages.

## 3. Verify cost per width (code 2K, `TONA_DRAFT_WIDTH=k`, median pass ms of `TONA_DRAFT_LOG`, 176 to 286 passes per cell)

| Width (k + 1) | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| base `23a74b54` | 14.08 | 16.82 | 19.18 | 21.53 | 24.39 | 27.89 | 30.23 |
| new `bf6ba96a` | **11.74** | **13.57** | **15.43** | **17.90** | **19.65** | **21.54** | **24.66** |
| change | -17 % | -19 % | -20 % | -17 % | -19 % | -23 % | -18 % |

Target width 8 at 18 ms: not met (24.7). Decode tok/s with the fixed width (code 2K, mean of 2 requests):

| k (drafts) | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| base | 79.3 | 87.1 | 87.4 | 86.3 | 81.3 | 75.1 | 70.7 |
| new | 106.3 | 116.8 | 117.4 | 111.5 | 107.2 | 100.7 | 90.7 |

These medians replace the resident cost table (`5795beb1`): verify {9.8, 11.7, 13.6, 15.4, 17.9, 19.7, 21.5, 24.7} ms
for widths 1 to 8, drafter 5.6 ms (5.1 plus the injection).

## 4. Speed matrix (base `23a74b54` against new `5795beb1`)

Decode tok/s, B=1, 256 tokens, 6 runs per cell (3 requests x 2 server starts, arms in opposite order per round), mean
(min-max); tokens per pass of dflash in the last column. Equal SHA across all four arms for every (workload, run):
0 of 18 pairs differ.

| Workload (prompt tokens) | base plain | base dflash | new plain | new dflash | new dflash / new plain | new dflash / base dflash | new plain / base plain | tokens per pass base / new |
|---|---|---|---|---|---|---|---|---|
| code (47) | 89.8 (89.3-90.4) | 174.1 (165.6-178.7) | 102.3 (102.1-102.7) | **206.8** (201.9-210.6) | +102 % | +19 % | +14 % | 5.27 / 5.09 |
| prose (48) | 88.9 (88.5-89.1) | 120.3 (116.3-124.8) | 102.0 (101.7-102.3) | **155.6** (154.1-158.4) | +53 % | +29 % | +15 % | 3.33 / 3.26 |
| code 2K (1,948) | 87.0 (86.5-87.5) | 90.6 (86.9-95.3) | 99.7 (99.2-100.3) | **111.2** (105.9-120.2) | +12 % | +23 % | +15 % | 1.66 / 1.78 |
| prose 2K (2,140) | 87.0 (86.4-87.4) | 106.9 (104.5-108.6) | 100.1 (99.8-100.4) | **140.0** (134.6-144.4) | +40 % | +31 % | +15 % | 3.10 / 3.11 |
| code 16K (14,511) | 82.8 (82.5-83.0) | 94.0 (89.1-99.1) | 93.3 (93.0-93.5) | **116.0** (110.3-123.2) | +24 % | +23 % | +13 % | 2.57 / 2.81 |
| prose 16K (15,190) | 82.5 (81.9-82.8) | 92.7 (85.9-100.9) | 93.0 (92.6-93.2) | **122.3** (110.6-133.3) | +32 % | +32 % | +13 % | 2.80 / 3.06 |

Read against the plan:
- Plain decode +13 to +15 % (expected +2 to +4 %): outside the expectation, a finding. The one-token pass gains more
  than `tona-bolt-bench` showed (section 5: -2 % between the old and new matvec choice, but both arms there already
  have the always-on parts): the NVFP4 nibble decode in 6 byte permutes (`lut16x8_s8`), IQ2_XXS signs from ALU with the
  grid in shared memory, and 4 rows per warp for the routed experts are active at width 1 too.
- dflash against its own plain: code 2K **+12 %** (target +15 %: not met, because plain itself got 15 % faster);
  against base plain +28 %. The cycle gate keeps code 2K at 1.78 tokens per pass; fixed width 2 or 3 gave 117 tok/s
  (section 3), so the gate gives away about 5 % here.
- dflash against base dflash: +19 to +32 % on every workload (expected +15 to +20 %): above the expectation.
- No cell is below plain.

GPU clock during the matrix: mean 1658 MHz over 471 samples (2 s), `SwPowerCap` active in 383 of them.

## 5. Pass time per width, old against new kernel choice in one build (`5795beb1`, `tona-bolt-bench`)

`--prompt 2048 --gen 64`, `TONA_CUDA_WIDE_MV=0` (the one-row kernels, also for the experts) against `1`, 2 rounds in
opposite order, ms per pass:

| Width | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| one-row kernels | 10.40 / 10.37 | 14.08 / 14.15 | 17.52 / 17.57 | 20.78 / 20.97 | 24.02 / 24.00 | 26.52 / 26.49 | 30.08 / 29.90 | 33.04 / 32.31 |
| wide kernels | 10.16 / 10.16 | 12.90 / 12.86 | 15.48 / 15.25 | 17.59 / 17.86 | 21.13 / 21.16 | 23.46 / 23.92 | 26.83 / 25.70 | 30.07 / 30.56 |
| change | -2 % | -9 % | -12 % | -15 % | -12 % | -11 % | -12 % | -7 % |

GPU clock: mean 1959 MHz over 430 samples (0.5 s), `SwPowerCap` in 92.

`tona-bolt-bench --check-widths 2,3,4,5,6,7,8` (`TONA_DETERMINISTIC=1`, 2048-token prompt): 0 positions differ at
every width.

## 6. Where the verify pass goes (Nsight Systems, decode passes after the prefill, `tona-bolt-bench`)

GPU busy time per pass, ms (kernels only; base `23a74b54` against new `5795beb1`):

| Kernel group | w1 base | w1 new | w3 base | w3 new | w8 base | w8 new |
|---|---|---|---|---|---|---|
| NVFP4 dense (SSM in/out, 80 per pass) | 3.37 | 3.05 | 3.86 | 3.47 | 7.03 | 5.94 |
| routed IQ2_XXS experts (up and down, 80) | 1.27 | 0.99 | 3.74 | 2.62 | 9.09 | 7.38 |
| shared IQ2_XXS experts (80) | 1.31 | 0.99 | 2.06 | 1.36 | 3.01 | 2.01 |
| Q8_0 (attention, latent, LM head; 113) | 1.66 | 1.65 | 1.94 | 1.74 | 3.22 | 2.03 |
| all kernels | 10.27 | 9.29 | 14.96 | 12.41 | 26.88 | 22.40 |

Matvec bandwidth, `test_cuda_matvec --bench` (`5795beb1`), GB/s; columns: one-row kernel, Tensor Cores, 2 and 4 rows
per lane group, the production choice (`launch_matvec`):

| Shape | nb 1 | nb 3 | nb 5 | nb 8 |
|---|---|---|---|---|
| NVFP4 18560 x 4096 (SSM in) | 837 / 626 / 853 / 833 / **840** | 474 / 457 / 608 / 686 / **686** | 417 / 437 / 500 / 552 / **553** | 292 / 429 / 383 / 365 / **452** |
| NVFP4 4096 x 8192 (SSM out) | 708 / 505 / 696 / 665 / **709** | 501 / 498 / 460 / 570 / **571** | 464 / 433 / 350 / 402 / **433** | 351 / 413 / 325 / 248 / **411** |
| Q8_0 4096 x 4096 (attention) | 791 / 736 / 746 / 767 / **793** | 677 / 714 / 629 / 717 / **718** | 612 / 695 / 605 / 535 / **694** | 442 / 633 / 456 / 617 / **634** |
| Q8_0 131072 x 4096 (LM head) | 926 / 861 / 793 / 768 / **836** | 629 / 626 / 748 / 811 / **757** | 472 / 518 / 521 / 606 / **585** | 468 / 532 / 445 / 575 / **521** |
| IQ2_XXS 5376 x 4096 (shared up) | 387 / 398 / 438 / 357 / **390** | 264 / 269 / 324 / 327 / **324** | 236 / 239 / 293 / 346 / **293** | 181 / 182 / 258 / 303 / **303** |
| BF16 4096 x 4096 (drafter q, o) | 894 / 885 / 885 / 884 / **893** | 852 / 806 / 804 / 803 / **848** | 672 / 784 / 779 / 780 / **779** | 303 / 467 / 466 / 467 / **467** |

Routed IQ2_XXS experts, 9 distinct experts per token, GB/s with 1 / 2 / 4 / 8 rows per warp: up 2048 x 1024 nb 1 393 /
479 / 501 / 500, nb 8 464 / 595 / 644 / 612; down 1024 x 2048 nb 1 387 / 430 / 492 / 455, nb 8 498 / 637 / 670 / 623.

Findings:
- The NVFP4 Tensor-Core kernel stays at 410 to 450 GB/s at 8 rows, under half the card's 936 GB/s: it is bound by its
  structure (decode of nibbles to int8 plus the scale per half-sub on CUDA cores, 3-stage
  cp.async ring, 256 tiles on 252 resident slots). Next step: decode to int8 once per stage in shared memory, and
  split K for the 4096-row matrices so the grid fills the 84 SMs twice.
- The routed experts are the largest item at every width (7.4 ms of 22.4 at width 8). A grouped kernel (one read of
  an expert for all tokens that route to it) was built and dropped before these runs: in development profiles it
  saved under 2 % of the width-8 pass, because the 8 tokens of a verify block share few of their 9 experts (not a
  measured result of this file). The lever is the per-row speed, 670 GB/s against the 936 GB/s of the card.
- The F32 router (`k_matvec_f32_v4`, 0.8 ms at width 8) and the per-token GQA split kernel (0.9 ms, it reads the KV
  of every token separately) are the next small items; an F32 rows variant was slower in development and was dropped.
- Q8_0 rows below 1024 inputs and the LM head stay off Tensor Cores (480 GB/s there: 16-row tiles starve).
- Clock: every profile window starts at 1755 to 1935 MHz under `SwPowerCap` and ends at 2040 MHz idle, so
  absolute times shift with the power cap by a few percent; base and new ran back to back.

## Quiet check and test conditions

`quiet_check` after all runs: ok (0.0 % CPU of other programs, 0.0 GiB VRAM held by others). Before the matrix the
check was not recorded: the script was missing in the run directory (finding of the run script, not of the
machine); the drafter and correctness runs before it show the same spread as before.

```text
- CPU: AMD Ryzen Threadripper 1920X 12-Core Processor, 12 cores / 24 threads
- GPU: NVIDIA GeForce RTX 3090 Ti, 24.0 GiB VRAM; power limit 280 W (default 450 W)
- RAM: 125.7 GiB, 121.1 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-147-generic (x86_64)
- Driver and toolkit: cuda 13.2, nvcc 13.2, NVIDIA driver 595.112.07
- cgroup limits of this shell: MemoryMax=85.3G, MemorySwapMax=0.0G
- Load average (1, 5, 15 min) after: 1.45, 1.35, 1.9; swap in use 0.02 GiB
- sandbox: yes (container)
- Build: cmake Release, -DTONA_CUDA_ARCHS=86, -DTONA_PORTABLE_X86=ON, g++-14; clean checkouts of 23a74b54, bf6ba96a, 5795beb1
```

## Open

- Targets of the ticket: drafter 5.1 ms (target 4), width-8 verify 24.7 ms in the server (target 18), code 2K +12 %
  over the new plain and +28 % over the old plain (target +15 % over plain). Levers in order: NVFP4 Tensor-Core
  kernel to 700+ GB/s (shared-memory int8 decode, split K), routed experts per row, the ~1 ms host time per draft
  (embedding upload and result copy into the graph), the gate at code 2K (fixed width 3 is 5 % faster).
- The resident cost table is measured on this card only; other cards use it scaled by bandwidth, unchecked.
- Rule 3 is not needed: no target number changed (bit-identical at every width, equal SHAs).

## sm_89 check (RTX 4090, 2026-11-29)

Correctness only, no speed numbers: the kernels of this file were measured on sm_86; this section runs the same checks on
Ada (sm_89) from a clean checkout of `9418ff55` (`git status` empty), and the base `23a74b54` for the plain arm.

Plan (written before the runs): scope = the checks of section 1 on sm_89; expectation = every check equal as on the
3090 Ti (0 values differ in `test_cuda_matvec`, 0 not bit-identical, equal SHAs in all arms, 0 `TONA_LILICORR_CHECK`
lines); a difference is a finding to report with its first differing position, not to fix here. Active tooling:
`TONA_DETERMINISTIC=1` in the model checks and the SHA runs, `TONA_LILICORR_CHECK=1` in the last arm,
`TONA_BACKEND=cuda`, `CUDA_VISIBLE_DEVICES=0`.

Build: cmake Release, `-DTONA_CUDA_ARCHS=89 -DTONA_PORTABLE_X86=ON`, g++ 14, nvcc 13.4; models verified against the
hashes of the source repositories (Ornith 35B Q4_K_M, Bolt 74B 24GB, LiLiCorr drafter: SHA-256 equal to the files
listed on the model pages). Shared cloud VM (the container is limited to about 10 cores of CPU time, 72 threads are
visible); another job (CPU-only) ran on it during part of these checks.

| Check | Result |
|---|---|
| `test_cuda_matvec` (all kernels against the replaced ones, NB = 1..8) | ok |
| `test_cuda_lilicorr` | ok (the two "NaN value(s) in LiLiCorr logits" warnings of the test appear identically in the base build) |
| `tona-check --widths 42 --ref 4`, `TONA_DETERMINISTIC=1`, Ornith 35B Q4_K_M | top-1 equal 4 of 4, 105 rows, **0 not bit-identical** |
| same, Bolt | top-1 equal 4 of 4, 105 rows, **0 not bit-identical** |
| `tona-bolt-bench --check-widths 2,3,4,5,6,7,8`, `TONA_DETERMINISTIC=1`, 2048-token prompt, Bolt (new and base build) | 0 positions differ at every width, in both builds |
| SHA of 256 tokens, 5 prompts (47 to 14,511 tokens), `TONA_DETERMINISTIC=1`: base plain, new plain, new dflash, new dflash with `TONA_LILICORR_CHECK=1` | all equal, 5 of 5 prompts in every arm |
| `TONA_LILICORR_CHECK=1` mismatch lines | 0 |

Output SHA-256 prefixes (equal in all four arms): code `bdb7b7e562441852`, prose `51cca314a975dd17`, code 2K
`1be01783c356ba47`, prose 2K `b2512b75e68d834e`, code 16K `5b6e2ba81230dd2f`.

Not run: `tona-check` has no `--check-widths` (that option belongs to `tona-bolt-bench`, which runs Bolt only), so Ornith
35B has the `tona-check --widths` check and no `--check-widths` run. The test conditions at the end of the run: GPU
free of other programs, 11 % of the threads used by other programs (the CPU job), kernel 6.8, driver 615.71.10; the
quiet check before the checks failed to run (the helper script `hw_win32.py` was missing on the VM), so there is no
before-record for the GPU runs.
