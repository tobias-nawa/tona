# CUDA: where the time of Ornith's long prefill goes on a 16 GB card (2026-12-24)

Question: which parts make up the prefill time of Ornith 1.5 35B A3B (Q4_K_M, 128 of 256 experts per layer on the card,
the rest in pinned host memory) at 32K and 128K prompt tokens on the RTX 5060 Ti 16 GB, how close is each part to the
ceiling of the card, and which part is the largest? Measurement only; no engine change except the timing tool.

## Plan (written before the run)

- The tool: `TONA_PREFILL_STAGES=1` records an event after each stage on the compute stream (the GPU time between two
  events belongs to the later stage), takes the host work while the stream idles (the bucket build) out of the next
  interval, and adds the busy time of the copy stream. One table per prefill request.
- Per length (32,768 and 131,072 prompt tokens, a cold prompt, one request of 1 answer token) two server starts, one
  request each. Lookback off, one conversation, `TONA_CTX_AUTO=1`, the expert profile of the model.
- Expectation: the stage rows add up to at least 90% of the pass time and the two runs of a length agree within 3%.
- Stop: when both runs of a length agree; no speed series, no third run.

## Result (build `0639e80a`, 2,048-token passes)

| Stage | 32K run 1 (ms) | 32K run 2 (ms) | 128K run 1 (ms) | 128K run 2 (ms) | Share 32K | Share 128K |
|---|---:|---:|---:|---:|---:|---:|
| Compute stream waits for the expert copy (PCIe) | 7,170 | 7,138 | 28,430 | 28,610 | 32.0% | 17.7% |
| Flash attention (10 of 40 layers) | 4,757 | 4,762 | 90,237 | 90,212 | 21.3% | 56.0% |
| Copied experts, gate and up GEMMs | 1,912 | 1,912 | 7,664 | 7,670 | 8.5% | 4.8% |
| DeltaNet scan, L2 norm and output gate | 1,642 | 1,645 | 6,589 | 6,591 | 7.3% | 4.1% |
| Card experts, gate and up GEMMs | 1,287 | 1,287 | 5,174 | 5,182 | 5.8% | 3.2% |
| Copied experts, down GEMM | 1,158 | 1,158 | 4,637 | 4,645 | 5.2% | 2.9% |
| DeltaNet input projections | 1,109 | 1,112 | 4,463 | 4,465 | 5.0% | 2.8% |
| Card experts, down GEMM | 811 | 812 | 3,255 | 3,254 | 3.6% | 2.0% |
| DeltaNet output projection | 471 | 472 | 1,892 | 1,892 | 2.1% | 1.2% |
| Router, shared expert, route readback | 325 | 326 | 1,316 | 1,312 | 1.5% | 0.8% |
| Attention q, k, v projections | 274 | 274 | 1,101 | 1,102 | 1.2% | 0.7% |
| Host: bucket build while the stream idles | 272 | 190 | 845 | 1,474 | 1.0% | 0.7% |
| Copied experts, task list upload | 236 | 235 | 1,040 | 991 | 1.1% | 0.6% |
| Attention gate and output projection | 196 | 196 | 776 | 776 | 0.9% | 0.5% |
| DeltaNet convolution | 168 | 168 | 673 | 674 | 0.8% | 0.4% |
| MoE combine | 139 | 139 | 557 | 557 | 0.6% | 0.3% |
| Norms and embedding | 123 | 122 | 462 | 467 | 0.5% | 0.3% |
| Attention rope and cache write | 93 | 94 | 375 | 375 | 0.4% | 0.2% |
| Copied experts, kernels before the wait | 88 | 88 | 364 | 360 | 0.4% | 0.2% |
| Card experts, other | 76 | 76 | 307 | 307 | 0.3% | 0.2% |
| Card experts, task list upload | 69 | 58 | 277 | 355 | 0.3% | 0.2% |
| End of pass | 43 | 44 | 176 | 179 | 0.2% | 0.1% |
| Copied experts, other | 0 | 0 | 2 | 2 | 0.0% | 0.0% |
| Wall time of the passes | 22,422 | 22,310 | 160,612 | 161,453 | 100% | 100% |

- Prefill speed (decode not involved): 32K 1,461 and 1,469 tok/s, 128K 816 and 812 tok/s. The two runs of a length differ
  by 0.5% in wall time and by 1% or less in every stage row.
- The rows add up to 100.0% of the wall time. That holds by construction (the intervals chain from the first to the last
  event); the check that carries information is that the only idle gap taken out is the bucket build (1.2% at 32K, 0.5%
  at 128K) and that the chain and the host clock agree to 0.01%.
- Copy stream busy: 11,675 and 11,647 ms at 32K (52% of the pass), 46,473 ms at 128K (29%). It overlaps the compute
  stream; the compute stream waits for it 32.0% (32K) and 17.7% (128K) of the pass.
- Largest part: at 32K the wait for the expert copy, at 128K flash attention (56.2%).

## Ceilings measured on the same card

- Pinned host to device copies, 1 GiB in total per size: 11.0 GB/s with 64 KiB copies, 13.6 GB/s with 590 KiB, 13.9 GB/s
  with 2 MiB, 14.1 GB/s with 16 MiB and 256 MiB. The link is PCIe 4.0 x8; the engine copies one expert matrix (about
  0.6 MiB) at a time, so it runs at 96% of the large-copy rate while copying.
- Tensor cores, `mma.sync` m16n16k16 with FP16 inputs and FP32 accumulators and operands in registers, 36 SMs: 93.2
  TFLOP/s.
- Attention at 128K: 2 x n_head (16) x head_dim (256) x N^2 = 1.41e14 FLOP per layer, 10 attention layers, 1.41e15 FLOP in
  90.2 s = 15.6 TFLOP/s, 17% of the tensor peak (32K: 18.5 TFLOP/s, 20%).
- If the wait for the copy were hidden, the pass at 32K would take 22.4 - 7.2 = 15.2 s (2,160 tok/s, +47%) and the pass
  at 128K 160.6 - 28.5 = 132.1 s (+21%). The copy stream would still be idle half of the time at 32K, so the copy is not
  the floor; the compute stream is.

## Step 2: copy the streamed experts of the next layer while this layer runs (build `6bf125cb`)

Plan (written before the run): the compute stream waits for the expert copy 32.0% of the pass at 32K and 17.7% at 128K.
A layer's streamed experts are nearly all hit at 2,048-token passes, so the copy of layer L+1 can start before the router
of L+1 has run. Two staging banks (one layer's streamed experts each, about 250 MB) sit behind the prefill pool in the
borrowed tail of the expert arena, so no expert slot and no context is given up; the plan borrows two more tail layers
for them, derived from 2 x streamed experts x stride / one layer and capped at the existing n_layer/4. Those layers are
emptied only in a request where the early copy runs. The early copy runs when the expected number of experts a pass
leaves unrouted, E (1 - k/E)^T, is at most 1 (T tokens in the pass, k experts per token; 175 tokens for Ornith), so short
prompts and chat turns keep the copy that moves only the hit experts. Expectation: wait hidden, 32K 22.4 s to about
15.2 s (+47%), with the copy stream busy 52% of the pass as the floor.

Result (prefill, cold prompt, 2,048-token passes, ABBA, `TONA_DETERMINISTIC=1`, load average 2 to 9 at the start of each
32K run):

| Prompt | Arm | Run order | Wall (s) | Prefill (tok/s) |
|---|---|---|---:|---:|
| 32K | after | 1 | 17.67 | 1,855 |
| 32K | before | 2 | 22.38 | 1,464 |
| 32K | before | 3 | 22.54 | 1,454 |
| 32K | after | 4 | 17.55 | 1,867 |
| 128K | after | 1 | 141.3 | 928 |
| 128K | before | 3 | 160.3 | 818 |
| 128K | after | 4 | 140.6 | 932 |

- 32K: +27.5% (both pairs the same way). 128K: +13.8% (the earlier `0639e80a` runs of 160.6 and 161.5 s agree with the
  before arm; arm 2 of the 128K chain is void because a kernel soft lockup of about 31 s hit the machine during it, so
  it is not used).
- Tokens: the answer of 24 tokens has the same SHA-256 prefix for before and after at 4K (851625668741bb7e), 32K
  (49acc2329e13efc4) and 128K (abea9c5396dd6a38).
- Share of the early-copied experts that the pass used: 96.8% at 32K, 96.4% at 128K.
- The first version (copy only, `eb9ad3a9`) gave +8% at 32K: the wait for the copy fell from 7.2 s to 0.3 s but a stall
  of 4.4 s appeared in the small task-list upload of the compute stream, which queues behind the large copy on the one
  host-to-device copy engine. Uploading the task lists of all batches of a layer in one copy before the early copy
  starts removed it.

Stage table after the change (shares of the wall time; two runs agree within 1 point; the full table of every run is in
the history of this file):

| Stage | 32K (ms) | 32K share | 128K (ms) | 128K share |
|---|---:|---:|---:|---:|
| Flash attention (10 of 40 layers) | 4,853 | 27.5% | 90,108 | 63.8% |
| Copied experts, gate and up GEMMs | 2,016 | 11.4% | 8,036 | 5.7% |
| DeltaNet scan, L2 norm and output gate | 1,660 | 9.4% | 6,645 | 4.7% |
| Compute stream waits for the expert copy | 1,636 | 9.3% | 6,554 | 4.6% |
| Card experts, gate and up GEMMs | 1,568 | 8.9% | 6,313 | 4.5% |
| Copied experts, down GEMM | 1,230 | 7.0% | 4,911 | 3.5% |
| DeltaNet input projections | 1,123 | 6.4% | 4,476 | 3.2% |
| Card experts, down GEMM | 790 | 4.5% | 3,122 | 2.2% |
| Task lists upload | 581 | 3.3% | 2,376 | 1.7% |
| Wall time of the passes | 17,671 | 100% | 141,322 | 100% |

The copy stream is busy 71.5% of the pass at 32K (12.6 s, 8% more than before because the whole streamed set of a
layer is copied) and 35.9% at 128K. At 32K the pass is within 1.4 s of that floor.

Decode (64 tokens, per request, 3 to 4 starts of each arm): a 29-token prompt (early copy off) decodes at 94.4 and
90.6 tok/s before and 94.4 and 92.0 tok/s after; a 1,514-token prompt (early copy on, tail layers refilled during the
answer) decodes at 107.3 and 114.6 tok/s before and 108.6 and 110.6 tok/s after, with a prefill of 1.0 s before and 0.9 s
after. The logs print times to 0.1 s, so the decode figures carry that resolution.

Attention is now 64% of the pass at 128K (90.1 s). A flash attention pass of 128K tokens does 1.41 PFLOP in 90.1 s,
15.6 TFLOP/s against a measured tensor peak of 93.2 TFLOP/s. The kernel (`kernels/flash_attn_tc.h`) is
FlashAttention-2 with `mma.sync` m16n8k16, 32 keys per tile, 128 threads per block, two blocks per SM; the split
between softmax and the matrix products is not measured yet.

## Prior art

- MoE-CORE (arXiv 2610.01950, 1 Oct 2026) stages complete expert layers in alternating buffers during prefill (abstract).
- Another open-source CUDA engine copies the missed experts of layer L+1 on a high-priority stream during the attention
  of layer L+1 at prefill width and reports +19 to +40% prefill speed at 22K tokens on three GeForce cards with identical
  output (its pull request 1580); its first version with a second staging bank cost 6 to 7% of chat speed on an 8 GB card.
- Attention on sm_120: a third-party tuned kernel reaches 92% of the peak on a different sm_120 card (275 of 300 TFLOP/s);
  reports that FlashAttention-4 does not run on sm_120 (no TMEM, no wgmma) are disputed; one microarchitecture analysis
  says FlashAttention on sm_120 is bound by the softmax (about 63% of the time). Not measured here.

### Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 cores / 122 threads
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, 15,848 MiB free before each start, PCIe 4.0 x8
- RAM: 396.4 GiB
- OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic (x86_64)
- Driver and toolkit: cuda 13.0, NVIDIA driver 580.196.07
- Build `0639e80a` (`5c8c38b2` plus the timing tool), `TONA_LOOKBACK=off`, `TONA_CTX_AUTO=1`, `TONA_SEQS=1`
- `tools/hw_report.py` and `tools/quiet_check.py` at 2026-12-24 10:04 (farm clock), after the runs: quiet_check ok, load average
  4.6 / 13.1 / 17.3, 3.6% of the CPU threads in use by other programs. During the runs a coverage job of another queue used the
  processors (load average 21 to 28 before and after each start); the host work of the passes (bucket build) stayed under
  1.3% of the pass time, so that load did not decide the figures.
