# Ornith prefill stages on the RX 9060 XT (HIP), 2026-12-24

Question: where does a long Ornith prefill spend its time on the HIP backend, and does it have the NVIDIA hole (the
compute stream waiting for expert copies)? Reference: `2026-12-24-cuda-ornith-prefill-stages.md` (RTX 5060 Ti).
Labels: all numbers are prefill (cold request, one answer token), never decode.

## Plan

- Scope: Ornith 1.5 35B A3B `Q4_K_M`, build `5c8c38b2` plus the stage timer (`engine/backends/hip/runtime/prefill_stages.h`,
  `TONA_PREFILL_STAGES=1`), prompts of 32,768 and 131,072 tokens, a fresh server start per run, `TONA_LOOKBACK=off`,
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
