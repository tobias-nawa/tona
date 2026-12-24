# Ornith prefill stages on the RX 9060 XT (HIP), 2026-12-24

Question: where does a long Ornith prefill spend its time on the HIP backend, and does it have the NVIDIA hole (the
compute stream waiting for expert copies)? Reference: `2026-12-24-cuda-ornith-prefill-stages.md` (RTX 5060 Ti).
Labels: all numbers are prefill (cold request, one answer token), never decode.

## Plan

- Scope: Ornith 1.5 35B A3B `Q4_K_M`, build `5c8c38b2` plus a stage timer (events on the compute stream at the stage
  boundaries, switched on by an environment variable; a diagnostic of these runs that is not part of the engine: a mark
  is a call and a branch per stage and layer, and a setting that only a measurement used is not worth a place in the
  start-up tables), prompts of 32,768 and 131,072 tokens, a fresh server start per run, `TONA_LOOKBACK=off`,
  `TONA_SEQS=1`, one answer token, two runs per length (a third at 32K, see below). Server-side prefill groups of up to
  30,720 tokens; the first and last group of a request are shorter.
- Method: events on the compute stream at every stage boundary; the GPU time between two marks belongs to the later
  label; host work while the stream idles is timed on the host clock and taken out of the next interval; busy time of the
  copy stream separately. One table per group, summed per request.
- Expectation (before the run): the experts of 256 per layer do not all fit in VRAM (147 slots per layer, 19.5 GB
  pinned), so a copy wait like on NVIDIA is possible; attention share grows with length.
- Proof: stages explain at least 90% of the pass; two runs within 3%, at 32K and 128K.
- Stop: when both lengths agree. Ceilings measured on the same card with `bench/micro/gpubench` (`wmma`, `pcie`).
- Tooling: `tools/hw_report.py`, `tools/quiet_check.py` (warning in all runs: 0.96 GiB VRAM held by others, desktop; no
  load of ours besides the run), privacy gate.

## Results (ms, sum over the groups of one request)

| Stage | 32K run 1 | 32K run 2 | 128K run 1 | 128K run 2 | share 32K | share 128K |
|---|---|---|---|---|---|---|
| Flash attention | 1,969 | 1,968 | 30,416 | 30,412 | 24.4% | 58.2% |
| DeltaNet input projections | 1,058 | 1,021 | 3,865 | 3,866 | 12.9% | 7.4% |
| Experts, gate and up GEMMs | 985 | 987 | 3,771 | 3,766 | 12.2% | 7.2% |
| Experts, down GEMM | 619 | 617 | 2,346 | 2,343 | 7.7% | 4.5% |
| DeltaNet scan | 561 | 534 | 2,077 | 2,072 | 6.8% | 4.0% |
| MoE combine, residual, norm | 460 | 460 | 1,823 | 1,822 | 5.7% | 3.5% |
| Router, shared expert, route readback | 341 | 321 | 1,226 | 1,226 | 4.1% | 2.3% |
| DeltaNet output projection | 293 | 282 | 1,058 | 1,061 | 3.6% | 2.0% |
| Attention q, k, v projections | 272 | 241 | 912 | 913 | 3.2% | 1.7% |
| DeltaNet convolution | 221 | 220 | 862 | 863 | 2.7% | 1.6% |
| Norms and embedding | 208 | 197 | 783 | 781 | 2.5% | 1.5% |
| Experts, SwiGLU | 175 | 175 | 702 | 701 | 2.2% | 1.3% |
| Scatter by expert | 154 | 154 | 614 | 615 | 1.9% | 1.2% |
| Attention rope and cache write | 137 | 138 | 539 | 538 | 1.7% | 1.0% |
| DeltaNet norm and output gate | 179 | 137 | 536 | 535 | 2.0% | 1.0% |
| Attention output projection | 89 | 89 | 346 | 347 | 1.1% | 0.7% |
| Experts, chunk by chunk (short first group) | 592 | 181 | 237 | 191 | 4.8% | 0.4% |
| Compute stream waits for the expert copy | 0.2 | 0.2 | 0.3 | 0.3 | 0.0% | 0.0% |
| Host spans (segments, grouping, loader wait) | 1 | 1 | 5 | 6 | 0.0% | 0.0% |
| Wall of all groups | 8,366 | 7,774 | 52,298 | 52,241 | | |
| Stages / wall | 0.9996 | 1.0000 | 1.0000 | 1.0000 | | |
| Copy stream busy (overlaps compute) | 499 | 497 | 1,394 | 1,395 | | |

- Coverage: the stages sum to 99.96% to 100.00% of the pass wall time (proof 1: at least 90%, met).
- Agreement at 128K: runs differ by 0.11% (met). At 32K the runs differ by 7.6% over the whole request, all of it in the
  first group of 529 tokens (887 ms and 294 ms, a cold start of the server). Without that group both runs are
  7,480 ms. A third run (separate start) gave groups of 326, 277, 354 ms for the 529-token group and 7,807, 7,766,
  7,880 ms in total (spread 1.5%); the two big groups differ by at most 0.5%. Cold-start variance of the first small
  group is the only noise source.
- The expert copy wait does not exist on this card: 0.2 ms of 7.5 s at 32K and 0.3 ms of 52 s at 128K. The copy stream
  is busy 1.4 s of 52 s and hides behind compute.

## Ceilings on the same card

| Quantity | Measured | Source |
|---|---|---|
| WMMA f16 to f32 peak | 96.7 TFLOPS | `gpubench wmma` (3 runs 96.64 to 96.69) |
| PCIe pinned H2D | 55.8 GB/s | `gpubench pcie`, 1 MiB pieces |
| VRAM read | 316.6 GB/s | `gpubench vram` |

Attention work, causal: 2 x n_head x head_dim x N^2 per attention layer; n_head 16, head_dim 256, 10 attention layers of
40 (`full_attention_interval` 4).

| Length | Attention work | Flash attention time | Achieved | Of WMMA peak |
|---|---|---|---|---|
| 32K | 88 TFLOP | 1.97 s | 44.7 TFLOPS | 46% |
| 128K | 1,407 TFLOP | 30.4 s | 46.3 TFLOPS | 48% |

(NVIDIA reference: 15.6 TFLOPS attention, 17% of peak.) The lever audit (`research/2026-11-20-lever-audit.md`) puts a
GEMM kernel at 48 TFLOPS and calls that about 0.6 of the sustained ceiling, so about 80 TFLOPS. Flash attention has
softmax between its two matrix products and will not reach a GEMM's ceiling, so 80 is an upper bound for it.

## Results (ms, sum over the groups of one request)

| Stage | 32K run 1 | 32K run 2 | 128K run 1 | 128K run 2 | share 32K | share 128K |
|---|---|---|---|---|---|---|
| Flash attention | 1,969 | 1,968 | 30,416 | 30,412 | 24.4% | 58.2% |
| DeltaNet input projections | 1,058 | 1,021 | 3,865 | 3,866 | 12.9% | 7.4% |
| Experts, gate and up GEMMs | 985 | 987 | 3,771 | 3,766 | 12.2% | 7.2% |
| Experts, down GEMM | 619 | 617 | 2,346 | 2,343 | 7.7% | 4.5% |
| DeltaNet scan | 561 | 534 | 2,077 | 2,072 | 6.8% | 4.0% |
| MoE combine, residual, norm | 460 | 460 | 1,823 | 1,822 | 5.7% | 3.5% |
| Router, shared expert, route readback | 341 | 321 | 1,226 | 1,226 | 4.1% | 2.3% |
| DeltaNet output projection | 293 | 282 | 1,058 | 1,061 | 3.6% | 2.0% |
| Attention q, k, v projections | 272 | 241 | 912 | 913 | 3.2% | 1.7% |
| DeltaNet convolution | 221 | 220 | 862 | 863 | 2.7% | 1.6% |
| Norms and embedding | 208 | 197 | 783 | 781 | 2.5% | 1.5% |
| Experts, SwiGLU | 175 | 175 | 702 | 701 | 2.2% | 1.3% |
| Scatter by expert | 154 | 154 | 614 | 615 | 1.9% | 1.2% |
| Attention rope and cache write | 137 | 138 | 539 | 538 | 1.7% | 1.0% |
| DeltaNet norm and output gate | 179 | 137 | 536 | 535 | 2.0% | 1.0% |
| Attention output projection | 89 | 89 | 346 | 347 | 1.1% | 0.7% |
| Experts, chunk by chunk (short first group) | 592 | 181 | 237 | 191 | 4.8% | 0.4% |
| Compute stream waits for the expert copy | 0.2 | 0.2 | 0.3 | 0.3 | 0.0% | 0.0% |
| Host spans (segments, grouping, loader wait) | 1 | 1 | 5 | 6 | 0.0% | 0.0% |
| Wall of all groups | 8,366 | 7,774 | 52,298 | 52,241 | | |
| Stages / wall | 0.9996 | 1.0000 | 1.0000 | 1.0000 | | |
| Copy stream busy (overlaps compute) | 499 | 497 | 1,394 | 1,395 | | |

- Coverage: the stages sum to 99.96% to 100.00% of the pass wall time (proof 1: at least 90%, met).
- Agreement at 128K: runs differ by 0.11% (met). At 32K the runs differ by 7.6% over the whole request, all of it in the
  first group of 529 tokens (887 ms and 294 ms, a cold start of the server). Without that group both runs are
  7,480 ms. A third run (separate start) gave groups of 326, 277, 354 ms for the 529-token group and 7,807, 7,766,
  7,880 ms in total (spread 1.5%); the two big groups differ by at most 0.5%. Cold-start variance of the first small
  group is the only noise source.
- The expert copy wait does not exist on this card: 0.2 ms of 7.5 s at 32K and 0.3 ms of 52 s at 128K. The copy stream
  is busy 1.4 s of 52 s and hides behind compute.

## Ceilings on the same card

| Quantity | Measured | Source |
|---|---|---|
| WMMA f16 to f32 peak | 96.7 TFLOPS | `gpubench wmma` (3 runs 96.64 to 96.69) |
| PCIe pinned H2D | 55.8 GB/s | `gpubench pcie`, 1 MiB pieces |
| VRAM read | 316.6 GB/s | `gpubench vram` |

Attention work, causal: 2 x n_head x head_dim x N^2 per attention layer; n_head 16, head_dim 256, 10 attention layers of
40 (`full_attention_interval` 4).

| Length | Attention work | Flash attention time | Achieved | Of WMMA peak |
|---|---|---|---|---|
| 32K | 88 TFLOP | 1.97 s | 44.7 TFLOPS | 46% |
| 128K | 1,407 TFLOP | 30.4 s | 46.3 TFLOPS | 48% |

(NVIDIA reference: 15.6 TFLOPS attention, 17% of peak.) Sustained ceiling for a WMMA GEMM kernel on this card is about
0.6 of peak (`research/2026-11-20-lever-audit.md`, 48 TFLOPS measured there).

## Result

- Largest part: flash attention, 24.4% at 32K and 58.2% at 128K (30.4 s of 52.3 s).
- No copy hole: the 32% wait of NVIDIA at 32K is 0.0% here.
- Ceiling versus current: attention runs at 46 to 48% of the WMMA peak (46.3 TFLOPS at 128K). Against the upper bound of
  80 TFLOPS the pass would lose up to 12.8 s of 52.3 s (24%) at 128K and 0.9 s of 7.5 s (12%) at 32K; a realistic target
  is not measured yet (each 10 TFLOPS gained saves 5.4 s at 128K).
- Next in size at 128K: DeltaNet input projections 7.4%, expert gate/up 7.2%, expert down 4.5%; each one is a GEMM whose
  rate was not measured here.

## Repeat in a reserved quiet window

The first runs overlapped builds on the same machine (host side only; the stage times are GPU time). Both lengths were
repeated with no other build or test running, two fresh starts each:

| Length | Run 1 | Run 2 | Difference | Flash attention (run 1 / run 2) |
|---|---|---|---|---|
| 32K | 7,766 ms | 7,750 ms | 0.21% | see server logs, same share as above |
| 128K | 52,229 ms | 52,442 ms | 0.41% | 58% of the pass in both |

Both are within 3%. The table above (first runs) differs from the repeat by 0.2% at 32K (7,774 vs 7,750 ms) and 0.0% at
128K (52,241 vs 52,229 ms).

## Decision

HIP has no expert-copy hole on this card (0.0% wait at 32K and 128K, copy stream hidden); that question is closed. The
largest part is flash attention (58.2% at 128K); the next step is the attention limit study below.

# Attention limit study (same branch, kernel alone)

## Prior art in this repository (read before building anything)

`research/measurements/2026-11-19-prefill-attention.md` (rounds 1 and 2, #175) holds the history of `fattn_wave.h`:
the multi-tile kernel (11% of peak) became the wave kernel (45%), then two byte-equal steps (rescale skip, permlanex16)
gave 49% (hd 256, 2.93 us per token and layer at 16K). Tried and dropped there, not to be repeated:
double-buffered K/V staging (no gain), coalesced K/V loads (worse: bank conflicts of the transposed V^T writes),
FRAGS_AHEAD pipeline (no change), 32 waves per block at hd 128 (worse), Q in LDS or head split at hd 256 (not built,
spill is 3 VGPRs). Its ablations (hd 256, 16K): no staging -9%, same LDS address for all lanes -1.6%, softmax removed
-8% (54% of peak even then). Open there: a second row tile per wave (halves LDS reads per WMMA), pre-converted f16 K/V,
one score chain (changes numbers). Not found there: what limits the products themselves (54% of peak with softmax and
staging removed), which is the question here.

## Plan

- Question: what is the largest single cause between 46 TFLOPS (attention today) and the sustained GEMM value?
- Tool: `bench/micro/attn_ablate.hip` (copy of `k_fattn_prefill_wave` at hd 256, 16 heads, 2 KV heads, 16 waves per
  block, chunk 32, with variants that leave parts out; the variants give wrong results, only the time counts) and
  `bench/micro/lds_wmma.hip` (WMMA fed from the LDS with 1, 2 or 4 WMMAs per fragment read, against operands in
  registers). Shapes: 32K (one call from position 0) and 128K (the last 4,096 tokens of a 131,072 context, each sees
  about 129K keys; a full 128K call takes 30 s, the tail has the same keys per token).
- Gate to start: the full-kernel copy must show 44 to 46 TFLOPS at 32K and 128K, else the tool measures the wrong thing.
- Variants: no softmax; no staging after the first chunk; operands from registers (no LDS reads); each pair; products
  only; products only with one score chain; products only without the causal skip.
- Proof: the parts explain the distance from 46 TFLOPS to the sustained GEMM value within 10%.
- Stop: when the largest single cause is named. No kernel variant for production and no model runs.
- Tooling: `tools/hw_report.py`, `tools/quiet_check.py` before and after, medians of 5 launches, two processes.

## Lookups (2026-12-24)

- GPUOpen, WMMA guide for RDNA 4, part 1: operand layout (A and B K-major, eight consecutive elements per lane, 128-bit
  loads), the operand swap that is already in `fattn_wave.h`; no throughput, hazard, VGPR or LDS numbers.
- The RDNA4 ISA reference (hazard table, wait states, VGPR granularity, LDS rate) could not be fetched here (the AMD
  document portal answers with a script page, the PDF download timed out). The figures were measured instead
  (`lds_wmma.hip` below). Not read, open: `amd_matrix_instruction_calculator --architecture rdna4 --instruction
  v_wmma_f32_16x16x16_f16 --detail-instruction` for cycles per WMMA and register use.
- Dropped earlier (listed above, not to be repeated): double-buffered staging, coalesced K/V loads, FRAGS_AHEAD, 32 waves
  per block, Q in LDS, head split at hd 256. Open there and checked here: second row tile per wave, one score chain.

## Result: kernel alone (`attn_ablate`, hd 256, 16 heads, 2 KV heads, chunk 32, 16 waves; median of 5; two processes agree to 0.3%)

Gate: the full-kernel copy gives 45.8 TFLOPS at 32K and 45.1 at 128K (target 44 to 46), so the tool measures the
production kernel. 32K is one call from position 0 (8.8 TFLOP); 128K is the last 4,096 tokens of a 131,072 context
(8.7 TFLOP).

| Variant (results wrong by design) | 32K ms | 32K TFLOPS | 128K ms | 128K TFLOPS |
|---|---|---|---|---|
| full kernel | 192.0 | 45.8 | 192.0 | 45.1 |
| no softmax | 159.7 | 55.1 | 160.8 | 53.9 |
| no staging after the first chunk | 159.3 | 55.2 | 152.4 | 56.8 |
| K and V^T operands from registers (no LDS reads) | 141.0 | 62.4 | 134.5 | 64.4 |
| no softmax, no staging (products with LDS reads) | 129.4 | 68.0 | 124.6 | 69.5 |
| no softmax, no LDS reads (staging kept) | 113.1 | 77.8 | 106.6 | 81.2 |
| no staging, no LDS reads | 142.0 | 61.9 | 135.3 | 64.0 |
| products only (no softmax, staging, LDS reads) | 112.5 | 78.2 | 106.6 | 81.2 |
| products only, one score chain (changes numbers) | 105.2 | 83.6 | 99.6 | 86.9 |
| every second K and V^T fragment from registers (half the LDS read bytes and instructions) | 181.4 | 48.5 | 182.7 | 47.4 |
| K operand from registers only | 187.0 | 47.0 | 187.8 | 46.1 |
| V^T operand from registers only | 174.3 | 50.5 | 174.4 | 49.7 |
| half the LDS reads, no staging | 145.2 | 60.6 | 137.7 | 62.9 |

WMMA fed from the LDS (`lds_wmma.hip`, 8 independent accumulators per wave, 256 blocks; TFLOPS; one run each, the 16-wave
register-fed row varied 63 to 78 between runs and is not used):

| A operand | 8 waves per block | 16 waves per block |
|---|---|---|
| registers | 85 to 94 | not stable |
| one ds_read_b128 per WMMA (as in the kernel) | 64 to 69 | 56 to 69 |
| one read per 2 WMMAs | 82 to 83 | 74 to 83 |
| one read per 4 WMMAs | not run | 86 to 87 |
| one address for all lanes (no bank traffic) | not run | 97 to 99 |

## Where the distance goes (32K / 128K, ms of the kernel)

The sustained GEMM value is about 80 TFLOPS (lever audit: 48 TFLOPS is 0.6 of it); the products of this kernel with all
operands in registers reach 78.2 and 81.2 TFLOPS, so the floor and the reference agree. Distance of the kernel from the
floor: 79.5 ms at 32K, 85.4 ms at 128K.

| Part (removed alone from the full kernel) | 32K | 128K |
|---|---|---|
| LDS operand reads of K and V^T (one 512 B ds_read_b128 per WMMA) | 51.0 ms, 26.6% | 57.5 ms, 29.9% |
| Softmax (exp, max, sums, exchange between half waves) | 32.3 ms, 16.8% | 31.2 ms, 16.2% |
| Staging (global loads, int8 to f16, LDS stores, 2 barriers per chunk) | 32.7 ms, 17.0% | 39.6 ms, 20.6% |

- Reads plus softmax = 83.3 ms and 88.7 ms = 105% and 104% of the distance (proof 10%: met). Staging is not a third
  part: with the LDS reads removed it costs 1 ms at 32K and 0 at 128K (141.0 to 142.0, 134.5 to 135.3 ms), with the
  reads present it costs 33 to 40 ms. It is paid for through the LDS reads.
- Largest single cause: the LDS operand reads (26.6% at 32K, 29.9% at 128K), together with the staging stores that queue
  behind them in the same LDS pipe.
- The cost is not proportional to bytes. Half the read bytes and instructions save 10.6 ms (5.5%) at 32K and 9.3 ms
  (4.8%) at 128K, not half of 51 ms. V^T reads cost 17.7 ms (9.2%) and K reads 5.0 ms (2.6%) at the same bytes: the V^T
  fragments are read after the softmax chain and their latency is not hidden, the K fragments of the next step can be
  issued early. Without staging, half the reads cost almost nothing (145.2 against 141.9 ms), so the LDS pipe saturates
  where reads and staging overlap.
- Order of the sums: none of the proposals below changes the arithmetic of a row. The one-chain variant (7.3 ms, 3.8%
  of the kernel) does and is not proposed.

## Cause, target, proposal (no kernel variant built)

- Cause: the K and V^T operands are read from the LDS with one ds_read_b128 per WMMA (16 rows per wave, so no fragment
  is reused), and these reads share the LDS pipe with the staging stores. Removing the reads gives 62.4 and 64.4
  TFLOPS from 45.8 and 45.1. A WMMA fed this way runs at 56 to 69 TFLOPS in isolation against 85 to 94 from registers,
  and at 74 to 83 with one read per two WMMAs.
- Target with arithmetic (hd 256, kernel alone): with staging free (no-staging variant) 159.3 ms = 55 TFLOPS; the V^T
  reads hidden (bound of the V^T-from-registers variant) 174.3 ms = 50.5 TFLOPS; half the reads 181.4 ms = 48.5 TFLOPS.
  Realistic: 50 TFLOPS (+9%), upper bound for the same arithmetic order 55 TFLOPS (+20%); 80 TFLOPS needs the LDS reads
  and the softmax gone. At 128K, 50 TFLOPS makes the attention 28.2 s instead of 30.4 s (2.2 s, 4.2% of the pass),
  55 TFLOPS 25.6 s (4.8 s, 9.2%).
- Proposal (one): issue part of the V^T fragment reads before the softmax of the step (for example 4 of 16 fragments,
  16 VGPRs; the kernel has 3 spilled VGPRs at 256, so this has to be paid for by dropping the spills first) so that the
  LDS latency is not exposed after the exp chain; bound 17.7 ms (9.2%), expected half. Order of the sums: unchanged,
  every row sees the same operations in the same order, so the result stays bit-identical (`test_gpu_fattn
  --prefill-cmp`).
- Why not a second row tile per wave (half the reads): measured gain 5.5% at best, and at hd 256 a second tile needs
  about 384 VGPRs (64 for Q and 128 for the accumulator per tile) against a limit of 256; it fits only at hd 128 (Bolt).
- The Mac hint (bytes through on-chip memory) holds in part: the operand reads are the largest cost, but their cost
  here is not proportional to bytes (half the bytes saved 5%).

## Test of the proposal: V^T reads before the softmax (kernel alone, no production change)

Plan (before the run): `bench/micro/attn_opt.hip`, a copy of `k_fattn_prefill_wave` (hd 256, G 8, 16 waves, chunk 32)
that reads the first NPRE V^T fragments of a step right after the scores and pins them there
(`__builtin_amdgcn_sched_barrier`) so that the exp chain hides their latency. NPRE 0 is the kernel as it is; NPRE
2, 4, 8 are the three read counts (stop when more reads bring no more). Proof: output bits identical to NPRE 0 and at
least 2% faster at 32K and 128K in two processes. NPRE derived from the registers: the compiler report of the kernel
shows 254 of 256 VGPRs, so 2 VGPRs are free and one half8 fragment takes 4; NPRE 2 is the most that fits, the others test
the spill cost.

Step 1 (remove the 3 spilled VGPRs) is moot: with the toolchain of this machine (ROCm 10.1, `-O2`) every instantiation
of the wave kernel reports 0 spilled VGPRs and 0 scratch (hd 256: 254 to 255 VGPRs, occupancy 5; hd 128: 175 to 176
VGPRs, occupancy 8). The 3 spills of 2026-11-19 came from another compiler.

AMD's documents, second attempt: the ISA guide could not be fetched again, and a search for the RDNA4 hazard table and
VGPR allocation step returned only the LLVM hazard recognizer for gfx1250. Not read; the compiler's register report is
used.

| NPRE | VGPRs (spilled) | 32K ms (two processes) | 128K ms (two processes) | Bits |
|---|---|---|---|---|
| 0 | 254 (0) | 189.84, 189.77 | 186.94, 186.78 | reference |
| 2 | 255 (0) | 191.23, 191.01 (+0.7%) | 188.14, 188.20 (+0.7%) | identical |
| 4 | 256 (4) | 196.30, 196.06 (+3.3%) | 193.19, 193.22 (+3.4%) | identical |
| 8 | 256 (13) | 208.64, 208.57 (+9.9%) | 205.80, 206.06 (+10.1%) | identical |

Result: no count is faster; the proposal is refuted for this kernel. NPRE 2 fits the registers and is 0.7% slower;
more reads cost spills. The latency of the V^T reads is therefore not what the "V^T from registers" ablation measured
(17.7 ms): with the loads placed before the softmax the cost stays. Nothing goes into the kernel; no bit gate,
golden or A/B run was needed. Bolt (hd 128) and the other models using the kernel are unchanged because the kernel is.

Rerun of `attn_ablate` with the committed file (two processes): full kernel 192.2 and 192.3 ms at 128K, 192.2 ms at 32K
(first process 204.1 ms, a clock ramp, discarded); K operand from registers 187.0 to 188.1 ms, V^T operand from
registers 174.2 to 174.5 ms, same as before.

Open (not tried): why V^T reads cost more than K reads at equal bytes. Candidates: bank pattern of the V^T fragment reads
(row stride 80 bytes against 528 for K), the position after the softmax chain, the interaction with the transposed
b16 staging stores. A bank-conflict count (rocprofiler counters) or a variant with another V^T row stride would
separate them.

## Final form of `attn_opt.hip` and the two follow-up tests

Rerun with the final form of the file (two processes, ms; VGPRs in the compiler report: NPRE 0 248, 2 248, 4 256, 8 256 with
11 spilled; the change of the signature moved the allocation, the earlier form had 254, 255, 256 with 4 spilled, 256 with 13):

| NPRE | 32K | 128K | Bits |
|---|---|---|---|
| 0 | 189.56, 189.80 | 186.96, 186.84 | reference |
| 2 | 190.66, 190.53 (+0.6%) | 188.03, 187.61 (+0.5%) | identical |
| 4 | 190.63, 190.57 (+0.5%) | 187.75, 187.72 (+0.5%) | identical |
| 8 | 207.72, 207.52 (+9.6%) | 204.70, 204.59 (+9.5%) | identical |

The result of the first form stands: no count is faster.

Bank arithmetic and measurement for the V^T reads (`lds_wmma.hip`, stride sweep, 8 waves, one 16-byte read per WMMA, lane l
reads row l%16 and the 16 bytes at column (l/16) x 8 halves, like both fragment reads): the rate depends on the row stride
in dwords mod 32. Stride 0 mod 32: 14.5 TFLOPS (8-way conflict); 16 mod 32: 29; 8 mod 32: 54.5 to 55; 24 mod 32: 56 to 57; 4,
12, 20, 28 mod 32: 56 to 63 (best 61 to 63). K (132 dwords, 4 mod 32): 57.6; V^T (20 dwords, 20 mod 32): 49.3 at this size and
61 at 168 halves; dense 16 bytes per lane without row pattern: 72 to 92. So the row pattern costs about 25% against a
dense read and V^T sits in a slightly worse class than K, but the paper arithmetic (eight lanes without overlap) hides that
the hardware groups the lanes differently.

Variant with strides in the better class (`attn_stride.hip`: K 264 or 280 halves, V^T 88 halves = 44 dwords, LDS 62 KB, 254
VGPRs, 0 spilled; two processes, ms):

| K stride, V^T stride | 32K | 128K | Bits |
|---|---|---|---|
| 264, 40 (kernel) | 189.48 | 186.64, 186.91 | reference |
| 264, 88 | 189.02, 189.55 | 186.82, 187.01 | identical |
| 280, 88 | 189.56, 189.48 | 186.83, 187.11 | identical |

(The first 32K value of the first process, 200.8 ms, was a clock ramp and is not used.) No gain: the bank class of the
fragment reads is not what limits the kernel.

Transposed stores (`attn_ablate`, bit 256: one V^T store per item instead of eight, same global loads and conversion):
194.9 and 195.0 ms at 32K, 195.3 and 195.0 ms at 128K, against 191.7 to 192.3 for the full kernel (+1.6%, the sum of
eight values costs VALU); with the V^T operand also from registers 178.0 to 179.0 ms against 174.2 to 174.6 without the
stores' sum. The eight 2-byte stores are therefore not what makes the V^T reads expensive.

## Drop record

Dropped: reading V^T fragments before the softmax (NPRE 2, 4, 8), the stride change of K and V^T for the fragment reads, and
the single V^T store. Gain measured: none (0.5 to 0.7% slower for NPRE 2 and 4, 9.5% slower for 8, strides within 0.1%,
store variant 1.6% slower), bits identical in all of them. Cause measured: the kernel runs at 254 of 256 VGPRs, so a
fragment held across the softmax costs spills, and the LDS access cost of the fragment reads does not depend on the stride
class that the sweep separates (the sweep itself does: 14 to 63 TFLOPS in isolation, but the kernel is not limited by it).
What would reopen it:
- another compiler or a different instruction schedule that keeps the allocation under about 230 VGPRs (the final form of
  the file allocated 248 for the same source), which leaves room for 4 or more prefetched fragments;
- an architecture or mode with more than 256 VGPRs per wave (for example dynamic VGPR allocation, not tested here): it makes
  a second row tile per wave possible (half the fragment reads, measured bound 5.5%) and deeper prefetch;
- a gain on the K/V^T operand reads that does not cost registers (reading each fragment once for two waves is not possible in
  the LDS; a direct global-to-register path for V^T would remove the LDS reads, measured bound 9.2% for V^T).
Not reopened by: stride or padding of the LDS tiles, the transposed stores, double-buffered staging (2026-11-19).

## Matrix products of the prefill: TFLOPS per part and the cause (analysis, no kernel change)

Plan (before the runs): FLOP from the tensor shapes and the stage times above, against the 80 TFLOPS of a sustained GEMM
(48 TFLOPS is 0.6 of the sustained ceiling, `research/2026-11-20-lever-audit.md`); a part at 70 or more is done. For parts
clearly below, one ablation of the production Q4_K expert kernel (`bench/micro/gemm_ablate.hip`, a copy of `q4k_run<128>`
that is bit-identical to `k_gemm_q4k<128>`, checked by comparing the output). Shapes of one launch: 64 experts of 960 tokens
(the group size of 30,720 tokens times 8 experts over 256 experts is 960 tokens per expert), random Q4_K weights. Stop when the
cause is named or when the possible gain on the whole pass is under 2%. Tooling: `gemm_q_shapes.hip` (production `gemm_q`),
`gemm_ablate.hip`; two processes per run, 20 repetitions, median.

FLOP per part and layer from the shapes (d = 2048, expert ff = 512, 8 experts per token, DeltaNet outputs 8,192 + 4,096 + 4 x 32):

| Part (stage timer) | Layers | TFLOP at 32K / 128K | ms at 32K / 128K | TFLOPS at 32K / 128K |
|---|---|---|---|---|
| Expert gate and up (`2 x 2 x d x ff x 8` per token) | 40 | 44.4 / 175.8 | 985 / 3,771 | 45.1 / 46.6 |
| Expert down (`2 x ff x d x 8` per token) | 40 | 22.2 / 87.9 | 619 / 2,346 | 35.8 / 37.5 |
| DeltaNet input projections (`2 x d x 12,416` per token) | 30 | 50.4 / 199.8 | 1,058 / 3,865 | 47.7 / 51.7 |

All three are below 70. The stage times include the dequantizing work of the kernel, so the rate is an effective one.

Production `gemm_q` alone (`gemm_q_shapes`, 64 experts, two processes agree within 0.2% in all rows but one at 0.8%):
gate/up Q4_K 37.1 TFLOPS at 960 tokens and 32.6 at 240; down Q4_K 30.7 and 28.3; down Q6_K 31.1 and 28.8. The same order
as the stage rates (the pass has warm weights and varying token counts per expert).

Ablation (`gemm_ablate`, 960 tokens per expert; ms, TFLOPS; two processes, first / second):

| Variant | gate/up 512 x 2048 | down 2048 x 512 |
|---|---|---|
| Kernel as it is (output identical to `k_gemm_q4k<128>`) | 3.13 / 3.44 ms (41.2 / 37.5) | 3.71 / 4.09 ms (34.8 / 31.5) |
| Fragments from registers (no LDS reads) | 2.11 / 2.24 (61.1 / 57.5) | 2.87 / 3.10 (44.9 / 41.6) |
| No weight unpack in the loop | 2.20 / 2.32 (58.6 / 55.7) | 3.34 / 3.55 (38.6 / 36.3) |
| No X store to the LDS in the loop | 2.50 / 2.59 (51.5 / 49.8) | 3.54 / 3.91 (36.4 / 33.0) |
| No global loads in the loop | 2.15 / 2.22 (59.8 / 58.1) | 3.23 / 3.55 (40.0 / 36.3) |
| No unpack, no X store | 1.77 / 1.82 (72.7 / 70.9) | 2.95 / 3.26 (43.7 / 39.6) |
| No unpack, no X store, no global loads | 1.71 / 1.74 (75.2 / 73.9) | 2.97 / 3.08 (43.5 / 41.9) |
| Only the WMMA loop (no reads, unpack, stores, loads) | 1.55 / 1.56 (83.3 / 82.4) | 2.65 / 2.53 (48.6 / 51.0) |
| No tile store (accumulators kept alive) | 2.08 / 2.08 (62.1 / 62.0) | 2.78 / 2.77 (46.3 / 46.5) |
| Only the WMMA loop and no tile store | 1.35 / 1.35 (95.6 / 95.7) | 1.74 / 1.74 (73.9 / 74.2) |

Cause, gate/up (reaches 82 to 96 TFLOPS in the WMMA loop alone, so the loop is not the limit): the staging in the loop. Taking
out unpack, X store and global loads together removes 1.42 of the 1.58 ms distance to the WMMA-only time (90%, inside the
planned 10%); the single LDS buffer with two barriers per 64-wide K step keeps unpack and X store from overlapping the WMMA of
the same workgroup, and only the two workgroups per CU overlap each other. In addition the tile store of the f32 output costs
1.32 ms of 3.40 (39%; 126 MB written, then read again by the SwiGLU stage).

Cause, down (WMMA-only 48.6 to 51.0 TFLOPS): K is only 512 (8 steps of 64), so a tile pays its prologue and its 64 KB f32
store for few FLOP. The f32 output is 503 MB for 64 experts, 1.76 ms at the measured 285.8 GB/s write rate; removing the store
removes 1.30 ms of 4.08 (32%) and WMMA-only without store reaches 74 TFLOPS. Down is bound by the output write, the next
stage reads it again (combine).

Rerun with the committed form of `gemm_ablate.hip` (refactored for the size gates, two processes): gate/up 3.34 / 3.39 ms as
it is, 1.57 ms WMMA-only, 2.04 ms without the tile store, 1.35 ms WMMA-only without the store (one of the two processes gave
2.29 ms for that one row, an outlier against five other runs of 1.35); down 4.01 / 4.02 ms, 2.51 ms, 2.69 / 2.71 ms, 1.73 /
1.74 ms. The other rows agree with the table within 3%. The conclusions are unchanged.

Gain on the whole pass, bit-exact proposal (one): fuse the SwiGLU into the gate/up epilogue. One tile computes the gate rows
and the up rows of the same 64 ff columns (same K order per output, so the f32 sums are unchanged), applies the same SwiGLU
function to them and stores f16 A16 only: the f32 G and U writes (8 bytes per token, expert and column) become 2 bytes and
the separate SwiGLU stage (reads 8, writes 2 bytes) disappears. The first estimate used the "no tile store" ablation (39% store share, 6.0% at 32K and 3.4% at 128K) and was wrong: the
fused kernel does not reach the no-store speed. Measured instead (`bench/micro/gemm_gu_fused.hip`): the three stages 12 to 17%
shorter, so 14% of (gate/up + SwiGLU) = 2.1% of the pass at 32K and 1.2% at 128K; the engine run gave 2.6% and 2.2%
(`2026-12-24-hip-ornith-swiglu-fusion.md`). Bit exactness is expected and must
be proven with `TONA_DETERMINISTIC=1` goldens and the bit gate. Not proposed: f16 outputs for down (changes numbers) and
atomics in the combine (order of sums). The DeltaNet input projections use the same kernel (47.7 / 51.7 TFLOPS); their
share of the staging cause was not separated here (outputs are 4 bytes per 4,096 FLOP, so the store is not their limit).
Built, see the file named above.
