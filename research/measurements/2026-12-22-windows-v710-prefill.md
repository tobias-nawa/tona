# Windows HIP on a Radeon PRO V710: why prefill ran at a fifth of the Linux rate, and the baseline of the five models (#1316)

## Plan

- **Question**: Prefill on the Windows card (Ornith 4K 927 tok/s, Qwen4 712) is 5 to 6 times slower than on the Linux
  RX 9060 XT (about 5,000 and 4,200). Is the link, the GEMM, or the gaps between launches the limit, and is the cause in
  the Windows path or in the VM?
- **Method**: raw ceilings of the card first (copy, kernel read, launch cost, WMMA), then a per-kernel split of one warm
  4K Ornith prefill (`HIP_LAUNCH_BLOCKING=1`, `AMD_LOG_LEVEL=5`, `AMD_LOG_MASK=0x80`: the PAL log prints the name of
  every dispatch with a microsecond stamp; the difference between two stamps is the kernel time), then the kernel that
  dominates in isolation (scratch program calling `gemm_f16` on the shapes of the prefill, checked against a double sum).
- **Expectation**: GEMM and link bound; gaps negligible (launch plus sync 0.11 ms).
- **Workload**: `tona-hip-bench` (4,000-token prompt, 4 prefill rounds, `TONA_DETERMINISTIC=1`) and `tona-server` with
  one request per size; prefill rate = prompt tokens / computed seconds of the server's `Request:` line.
- **Active tooling**: `TONA_DETERMINISTIC=1`, `TONA_GEMM_LOG`, ROCm 7.2.1, driver 32.0.31019.6049.

### Test conditions

- CPU: AMD EPYC 9V64 32-Core Processor, 6 cores / 12 threads
- GPU: AMD Radeon PRO V710 MxGPU, 12.7 GiB VRAM, `gfx1101`, 27 WGPs
- RAM: 64.0 GiB; OS disk 0.16 GB/s sequential read (3 GB in 18.6 s)
- OS: Windows 11 (AMD64); ROCm 7.2.1; driver 32.0.31019.6049
- Quiet check: single-user VM, one job at a time, no build during a timed run; `tools/quiet_check.py` and
  `tools/hw_report.py` are Linux tools and were not run.

## Results

### Ceilings of this card (scratch probe, 3 runs each)

| Path | Rate or time |
|---|---|
| Host to device, pinned, 64 MB copies | 12.9 to 13.05 GB/s |
| Device to host | 13.3 to 14.4 GB/s |
| Device to device copy | 82 GB/s |
| Kernel read of VRAM | 177 GB/s |
| Kernel read of pinned host memory | 11.7 to 13.9 GB/s |
| Launch plus stream sync / event sync | 111 / 117 us |
| Back-to-back tiny launches | 1.8 us |
| WMMA f16 peak (register-only kernel, 27 WGPs) | about 70 TFLOPS (one clean run of three; noisy) |

The link of this VM is 13 GB/s; the link of a physical Windows PC is not known from this run. Gaps between launches are
small: the 3,800 launches of a 4K prefill cost 0.4 s only if every one were synchronous, and they are not.

### Split of one warm 4K Ornith prefill

Per-kernel times from the PAL log (blocked launches, 4.56 s against 4.3 s unblocked, so serializing costs 6%):

| Kernel group | Before the fix | After the fix |
|---|---|---|
| Dense f16 GEMM (`k_gemm2<256>`, `k_gemm2<128>`; `k_gemm` after) | 63.4% (50.1 + 13.3) | 30.5% |
| Expert GEMM on quantized weights (`k_gemm_q2`) | 10.9% | 18.6% |
| DeltaNet (`k_dn_norm_silu`, `k_dn_conv_l2_k4`, `k_dn_wave`) | 7.2% (conv not listed) | 19.2% |
| Routing step (`k_route`) | not in the top list | 7.9% |
| Prefill attention (`k_fattn_prefill_wave`) | 3.1% | 5.8% |
| `k_moe_sum_res_norm16`, `k_dequant`, `k_qsa_prep`, `k_swiglu16_v4`, `k_scatter` | 5.6% (first two) | 4.6 + 4.4 + 3.1 + 2.8 + 1.1% |

The shares are of the time between dispatch stamps. `k_route` averages 5.7 ms for 4,000 tokens, far more than its
work; the stamp interval after it contains the host wait for the expert counts and the copies issued after it (inferred
from the code path, not isolated by a run), so it marks the point where the GPU waits for the host and the link.

The 63% share was a register spill: with the ROCm 7.2.1 compiler `k_gemm2<256>` spills 541 VGPRs and `k_gemm2<128>`
163 on gfx1101 (1168 B of scratch per lane), because the gfx11 WMMA fragments take 8 VGPRs per operand and the four K
steps of a tile were unrolled so that all their LDS loads were hoisted. The Linux ROCm 10.1 compiler builds the same
source with 233 VGPRs and no spill; the effect on a Linux RDNA3 card is not measured.

GEMM alone (`gemm_f16` on the five shapes of the prefill, T = 3999; maximum error against a double sum below 3e-5,
identical hashes in all variants):

| Shape N x K | Spilling second generation | First generation | Second generation, K steps not unrolled (the fix) |
|---|---|---|---|
| 8192 x 2048 | 4.59 TFLOPS | 19.6 | 22.6 |
| 4096 x 2048 | 4.62 | 20.0 | 25.7 |
| 2048 x 4096 | 7.85 | 24.6 | 26.2 |
| 512 x 2048 | 7.15 | 39.7 (short run), 19.7 (sustained) | 23.8 |
| 2048 x 512 | 7.14 | 38.7 | 40.4 |

The card sustains about 20 to 26 TFLOPS on this GEMM; the short runs of the small shapes boost higher. The peak of
the WMMA units is about 70 TFLOPS, so the kernel is at one third of the ceiling; the loop of the tile, not the
spill, is what is left (next step only with a profile of the LDS traffic).

Ornith 4K prefill, `tona-hip-bench`, 4 rounds: 927 to 934 tok/s before; 1,441 / 1,475 / 1,460 / 1,463 with the first
generation selected on gfx11; 1,455 / 1,463 / 1,481 / 1,479 with the fix as committed (spread below 1%). First-logits
hash `0e6b91bf6be034f6` and generated-ids hash `da3bc932ababc8a3` unchanged in all three.

`TONA_PREFILL_FP8` 0 and 1 give the same rate (927 to 934 tok/s) and the same hashes on gfx1101: the FP8 route is
gated off on RDNA3, so there is no 8-bit prefill path on this card.

### Fixed cost of a short prompt

A 63-token Ornith prefill with generation takes 0.8 s, a 599-token prompt 1.6 s. The API log (`AMD_LOG_LEVEL=3`) of the
63-token case shows 12.46 GB of host-to-device expert copies (3,462 copies of 2.04 MB and 3,048 of 1.77 MB) in 1.65 s:
the prompt touches almost every expert of every layer and only about 100 of 256 per layer are resident in VRAM. At
13 GB/s that is 0.95 s, so the fixed cost of a short prompt is the link of this VM.

### Baselines with the fix (server, warm, prefill = prompt tokens / computed seconds, decode with the default drafter)

| Model (drafter) | Prefill, about 4K | Prefill, 13K to 18K | Decode (3 runs, 200 tokens) | Tokens per pass | Link share of plain decode |
|---|---|---|---|---|---|
| Ornith 1.5 35B-A3B Q4_K_M (embedded MTP) | 1,630 to 1,780 (4 prompts, 4,080 to 5,171 tokens) | 1,740 (17.7K, 10.2 s; 17.6K, 10.1 s) | 43.0 / 50.6 / 52.0 | 2.55 to 2.69 | 20% |
| Bienenelfe 1.1 IQ2_XS (none) | 1,270 (3,936 tokens, 3.1 s) | 1,280 (17.3K, 13.5 s) | 30.0 / 37.1 / 37.7 | 1.00 | 11% |
| Inkling 2 Mini IQ3_S (DSpark) | 860 (4,924, 5.7 s) | 800 (13.0K, 16.2 s) | 35.4 / 33.5 / 32.9 | 2.1 to 2.5 | experts read in place |
| Bolt 74B-A9B (LiLiCorr) | 670 (3,957, 5.9 s) | 720 (17.4K, 24.2 s) | 28.2 / 34.8 / 30.7 | 4.2 to 5.0 | 8% |
| Qwen4 35B-A3B Q4_K_M (MTP), file in the cache | 620 to 740 (3,749 to 4,449 tokens) | 890 (17.7K, 20.0 s) | 27.9 / 38.2 / 39.8 and later 33.7 / 44.4 / 43.6 | 2.0 to 2.6 | 9% |

Link share = megabytes reloaded per token (bench line `experts during decode`) x decode rate without drafter / 13 GB/s:
Ornith 100 MB x 25.6 tok/s, Qwen4 77 x 15.8, Bolt 51 x 20.5, Bienenelfe 57 x 25.2. Decode is not link bound on this VM
(at most 20%); 28 to 30 experts per token are computed by the 6 cores of the host, which is the likelier limit (not
separated by a run).

Linux RX 9060 XT yardstick (coordinator): Ornith 4K prefill about 5,000, decode 88 plain / 126 with MTP; Qwen4 4K prefill
about 4,200, decode 62 / 95. Ornith on this VM reaches 1,700 and 50 (about 3 and 2 times lower).

### Ceiling of the VM against what is reached, Ornith 4K prefill

Arithmetic, not a run: link 12 to 12.5 GB of experts that are not resident (from the 63-token case; the 4K case was not
counted), 0.95 s at 13 GB/s. Compute: the dense GEMMs of the prefill are 24 TFLOP (sum over the shapes of
`TONA_GEMM_LOG`), the expert GEMMs about 8 TFLOP (8 experts x 3 matrices x 2 x 2048 x 512 x 4,000 tokens x 40 layers);
at the sustained 24 TFLOPS that is 1.35 s. This card starts no other work of the process while a kernel runs (copy and
kernel do not overlap, see `2026-12-22-windows-prefetch-copy.md`), so the two add: 2.3 s against 2.7 s measured, 85% of
that ceiling. On a card where the copy engine overlaps with compute the ceiling is the larger of the two, about 1.35 s,
and 2.7 s would be half of it; this is not measured.

### Qwen4 prefill read the per-layer embedding table from disk one row at a time

Cause: Qwen4 keeps a 12.6 GB table of per-layer embedding rows in the file (the 12.5 GB of dense weights are this
table; the other dense tensors are 2.2 GB, the experts 18.1 GB). `embed_tokens()` reads the rows of the prompt with
`DirectRows`. On Linux that is an io_uring ring with up to 256 requests in flight; the Windows stand-in issued one
synchronous `ReadFile` per row. When the rows are not in the file cache each read costs the disk latency of the VM
(Page Reads/sec 400 to 580, process working set and page faults flat, which is why they looked like "pages that do not
stay": the pages stayed, the reads were for rows not yet read). The cache holds only what other models left room for:
the standby list was constant at 36.9 GB.

Fix: `base/io/uring_win32.cpp` keeps a window of 64 overlapped reads in flight (the handle is opened with
`FILE_FLAG_OVERLAPPED`; on an error the requests in flight are cancelled and drained before the buffers go away).

Qwen4 server, cache evicted by running the Bolt and Bienenelfe benches first, three distinct prompts in one server:

| Request | Before (single reads) | After (64 in flight) |
|---|---|---|
| 1st, about 4K tokens | 68.1 s (3,749 tokens) | 9.2 s (4,277 tokens) |
| 2nd | 51.1 s (3,777) | 7.3 s (4,409) |
| 3rd | 82.1 s (4,182) | 3.9 s (4,550) |
| Model load | 152.6 s | 170.6 s (cold disk) |

With the file in the cache the same prompts take 3.1 to 3.4 s (3,749 to 4,182 tokens) both before and after. The
last row is cold-disk time at 0.16 GB/s and is not a product number. The prefill of the first request after a cold
start is still limited by the disk; the table is read as the prompts need it.
