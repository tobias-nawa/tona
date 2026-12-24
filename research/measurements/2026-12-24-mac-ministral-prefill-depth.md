# Ministral 3 14B Q4_K_M prefill at depth on M1 Max 32 GB: GPU time per part

## Plan (written before run 1)
- Scope: run 1, one prefill of 92,160 tokens (45 chunks of 2,048) through tona-bench -p 92160 -d 1 -r 0 --ctx 94208,
  about 35 min. Run 2, the same up to 47,104 tokens (23 chunks), about 11 min. Release head 26b29c93 plus a local
  measurement patch (parts qkv, rope_kv, kv8_f16, attend, o_proj, ffn; one line per chunk), not committed.
- Proof: the parts explain at least 90% of the wall time per chunk (pre-check at 4K: 99.2% in chunk 2). Run 2 agrees
  with run 1 within 3% in the chunks around 45K.
- Expectation: ffn, qkv and o_proj stay constant per chunk (8.80 + 1.10 + 0.75 s at 4K). attend grows linearly with
  depth: 1.48 s at a mean depth of 3K, so about 22 s at 45K and 44 s at 90K, ±30% (from the 4K slope). Chunk rate at
  45K about 2048 / (10.7 + 22) = 63 tok/s, at 90K 2048 / (10.7 + 44) = 37 tok/s. The stepped fill of 2026-12-24
  gave 73 tok/s over 0 to 45K and 34 tok/s over 45K to 90K, as averages over each range.
- Active tooling: TONA_M3_CHUNK_LOG=1 (local patch), the split into one command buffer per part (about 25 µs per
  part, research/measurements/2026-11-11-mac-dispatch.md). No TONA_DETERMINISTIC, no profiler beyond that.

### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 6.9, 32.75, 34.96
- CPU use by other programs over 0.5 s: 8.2 % of all threads
- sandbox: no
- Commit: `26b29c93` (release head of rc.9) plus the local measurement patch below

Quiet check before run 1:
- Quiet check (2026-12-24 10:50:13): warning
  - warning: other programs use 7.0 % of all CPU threads
  - warning: load average 6.9 is high (it lags a minute)
After run 1:
- Quiet check (2026-12-24 11:18:20): warning
  - warning: other programs use 12.1 % of all CPU threads
Before run 2:
- Quiet check (2026-12-24 11:19:20): warning
  - warning: other programs use 8.3 % of all CPU threads
After run 2:
- Quiet check (2026-12-24 11:27:54): warning
  - warning: other programs use 9.4 % of all CPU threads

The GPU was free in both runs. The measurement patch, not committed: `part()` splits in `ministral3/pass.mm` before
qkv, rope_kv, kv8_f16 (int8 cache to F16 tiles), o_proj and ffn, next to the existing attend split; `Runner::by_layer`
writes one line per chunk with wall time and GPU time per part (`-logs/run*-chunks.txt`). The split adds a command
buffer per part, so these runs are a profile, not a speed result, and no BENCHMARKS row.

## Results

Prefill, chunks of 2,048 tokens, run 1 (to 92,160 tokens, 1,677 s, 55.0 tok/s over the whole fill):

| Chunk at | Wall s | Parts explain | Attend s | FFN s | QKV s | O-proj s | Chunk rate (prefill) |
|---|---|---|---|---|---|---|---|
| 0 | 12.84 | 88.6% | 0.54 | 8.94 | 1.12 | 0.75 | 159.5 tok/s |
| 10,240 | 17.21 | 93.0% | 5.34 | 8.80 | 1.10 | 0.75 | 119.0 tok/s |
| 20,480 | 22.26 | 93.3% | 10.10 | 8.79 | 1.10 | 0.75 | 92.0 tok/s |
| 30,720 | 28.05 | 93.5% | 15.56 | 8.79 | 1.10 | 0.75 | 73.0 tok/s |
| 45,056 | 36.20 | 93.6% | 23.19 | 8.79 | 1.10 | 0.75 | 56.6 tok/s |
| 61,440 | 54.07 | 92.8% | 39.43 | 8.79 | 1.10 | 0.76 | 37.9 tok/s |
| 71,680 | 49.77 | 94.3% | 36.20 | 8.79 | 1.10 | 0.75 | 41.1 tok/s |
| 81,920 | 60.18 | 87.2% | 41.71 | 8.78 | 1.10 | 0.76 | 34.0 tok/s |
| 90,112 | 70.06 | 89.5% | 51.94 | 8.79 | 1.10 | 0.75 | 29.2 tok/s |

Run 2 (to 47,104 tokens) against run 1:

| Chunk at | Wall run 1 | Wall run 2 | Attend run 1 | Attend run 2 | Gap run 1 | Gap run 2 |
|---|---|---|---|---|---|---|
| 2,048 | 13.08 | 12.28 | 1.48 | 1.48 | 0.95 | 0.15 |
| 20,480 | 22.26 | 20.93 | 10.10 | 10.11 | 1.49 | 0.15 |
| 45,056 | 36.20 | 34.07 | 23.19 | 23.19 | 2.30 | 0.18 |

The gap is wall time minus the GPU time of all buffers. Every GPU part repeats within 0.1%; the wall time of the
chunks at 41K to 47K differs by 5.8%, all of it in the gap. In run 2 the parts explain 99.5% of the wall time.

## Reading

- Attention grows linearly with depth (about 0.49 ms per chunk per 1K of depth, all chunks), FFN, QKV and O-proj stay
  constant (10.64 s per chunk). At 45K attention is 64% of the chunk, at 90K 74%.
- Attention at 45K: 2,048 x 40 layers x 32 heads x 4 x 128 x 46,080 = 61.8 TFLOP in 23.19 s = 2.67 TFLOPS, 25% of
  the FP16 peak of 10.6 TFLOPS (32 cores x 128 lanes x 2 x 1.296 GHz). The matmuls of the same chunk: 49.8 TFLOP in
  10.64 s = 4.68 TFLOPS, 44%.
- Ceiling for the next step, attention at the matmuls' rate: a chunk at 45K in about 26 s (78 tok/s, +38%), at 90K
  in about 48 s (43 tok/s, +47%).
- Against the plan: attend at 45K 23.2 s (expected 22 s ±30%), at 90K 51.9 s (expected 44 s ±30%); chunk rate at 45K
  56.6 tok/s (expected 63), at 90K 29.2 tok/s (expected 37). The 90K miss is the gap below, not the kernels.
- Unexplained, not chased: in run 1 the gap rises from about 3 s to about 7.5 s per chunk from 77K on (8 to 11% of
  the wall time). Run 2 did not reach that depth. One outlier at 61K: attend 39.4 s against about 32 s on both sides.

## The attention kernel alone (`tests/test_attend_prefill_g4.mm`)

One layer of a 2,048-token chunk on random data, slices of 512 as in the model, best of 3 after a warmup, M1 Max.
Error: |o - ref| / |ref| per output row (token, head) against a double reference on the CPU, 4,096 cached positions
and 64 tokens. Today's kernel there: 2.71 TFLOPS, against 2.67 in the model at 45K, so the program measures the model's
case.

| Kernel | 45K | 90K | Worst error | Mean error | Note |
|---|---|---|---|---|---|
| attend_prefill_128_g4_f16 (today) | 2.72 TFLOPS | 2.71 | 1.95e-06 | 1.23e-06 | |
| v1: Q in float registers | 2.53 | 2.53 | 1.95e-06 | 1.23e-06 | bit for bit today's; registers cost occupancy |
| v2: 32-key tiles, K/V, Q, P as half | 3.23 | 3.22 | 4.32e-04 | 2.84e-04 | Q and P rounded to half |
| v3: v2 with 64-key tiles | 3.49 | 3.45 | 4.35e-04 | 2.84e-04 | documented attempt, no model run: trades accuracy for speed |
| v4: v2's structure in float | 2.93 | 2.92 | 1.80e-06 | 1.22e-06 | |
| v5: v4, K/V staged as half, widened in registers, 32 keys | 3.04 | 3.03 | 1.80e-06 | 1.22e-06 | bit for bit v4 |
| v5: the same with 64 keys | 3.29 | 3.27 | 1.81e-06 | 1.21e-06 | +20.8% at 45K, +20.4% at 90K over today |
| today's kernel on int8-rounded K/V | | | 1.12e-02 | 7.57e-03 | the error of the int8 cache itself |

Reading: half precision of Q and P brings most of v2's and v3's gain, though FP16 and FP32 FMA have the same rate on M1
(philipturner/metal-benchmarks). So the limit is moving K/V through threadgroup memory, not the multiply: staging the
FP16 cache tiles as half (lossless) and widening them in registers (v5) keeps today's error and takes most of the
gain. Every variant computes two slices bit for bit like one dispatch.

Prior art read (ideas only, no code taken; all MIT): metal-flash-attention (32 Q rows x 128 keys for FP16 D <= 128 on
M1/M2, Q in registers, 85% of the ALU reported for the forward pass), llama.cpp flash_attn_ext (64 keys per step,
4 simdgroups, f16 K/V loaded straight from device), MLX steel attention (bq 32, bk 16 at D = 128, 4 simdgroups).

## v5 (64-key tiles) in the model: speed

Plan: one pair, prefill of 47,104 tokens (tona-bench -p 47104 -d 1 -r 0 --ctx 49152, unprofiled), same build, today's
kernel and v5 through a switch that was removed afterwards. Expectation from the profile: attention about 280 of
512 s over 0 to 47K, 21% faster attention saves about 48 s, so about +10% for the whole prefill. Pair 1 gave twice
that, so a second pair ran in the other order, each run after a 2-chunk warmup fill and with the 1-minute load average
under 4.

| Pair | Today's kernel | v5 | Gain |
|---|---|---|---|
| 1, today first | 79.22 tok/s (596 s) | 94.37 tok/s (500 s) | +19.1% |
| 2, v5 first, warmup, load 1.8 | 73.60 tok/s (641 s) | 86.61 tok/s (545 s) | +17.7% |

Quiet check before pair 1: - Quiet check (2026-12-24 11:48:13): warning   - warning: other programs use 5.3 % of all CPU threads   - warning: load average 42.79 is high (it lags a minute)
Before pair 2: - Quiet check (2026-12-24 12:07:48): ok

Findings, open: the gain is about twice the expectation, and today's kernel unprofiled (73.6 to 79.2 tok/s) is slower
than with the measurement patch (run 2: 47,104 tokens in 512 s = 92 tok/s), whose only other effect is more command
buffers per layer. That is followed up apart.

## v5 in the model: quality (docs/backends/README.md#checks, items 1 and 2)

- tona-check against the CPU oracle, TONA_DETERMINISTIC=1, both kernels: 29 of 29 top-1 equal, worst relative
  deviation 5.36e-03 for both (the matmuls dominate it); --widths 7: 0 of 61 rows not bit-identical; --prefill 7: cut
  state byte-equal in 3 rounds.
- tona-width-nll --same-width -w 8 -p 16384 -n 2048 on work/quality code.txt and shell.txt, today's kernel against
  v5, scripts/nll-compare.py:

| Text | Tokens | Mean delta(-log p), 95% interval | KL | top-1 equal |
|---|---|---|---|---|
| code | 2,048 | +0.0001 [-0.0003, +0.0005] | 0.00006 [0.00005, 0.00008] | 99.90% |
| shell | 2,048 | +0.0001 [-0.0003, +0.0005] | 0.00005 [0.00004, 0.00005] | 99.80% |

Upper end below 0.01 nats in both texts: pass. Decision: attend_prefill_128_g4_k64 is Ministral's kernel on the FP16
cache; the variants v1 to v5-32 are in commit 7f58574d of the branch perf/metal-m3-attend.

## The slice sizer read the FFN as attention time

Plan: Ministral with v5 (k64), tona-bench -p 16384 then -p 47104 -d 1 -r 0, each run after a 4K warmup fill and with
the 1-minute load average under 4; a switch (removed afterwards) opened a command buffer per part of a layer (1) or
only after the attention (2). Expectation: under 3% at 16K, the open difference of 73 to 79 against 92 tok/s at 47K.
The per-chunk log (local, not committed) took wall time, GPU time, the attention parts and the attention buffer count.

| Prefill | No split | Split per part | Split after the attention |
|---|---|---|---|
| 16,384, alternating, 2 runs each | 143.99, 144.06 tok/s | 146.06, 146.11 tok/s | |
| 47,104 | 94.3 tok/s (499 s) | 101.4 tok/s (465 s) | 101.4 tok/s (465 s) |

- The gap between wall and GPU time is 0.9% and 0.8% of the run, about 0.16 s per chunk at every depth: no idle GPU
  and no stall between buffers. The GPU time itself differs, 494.8 against 460.8 s.
- Cause: the runners time the buffers opened as "attend" for the slice sizer (attn_slice.h), and the last one of a
  layer also held o_proj and the FFN up to the next layer, about 0.22 s per layer. The sizer took that as attention
  time and kept the slices small: 200 slices per chunk at 8K, 280 at 16K, 1,280 at 24K, against 40 (one per layer)
  with the split, 231 to 249 ms per attention buffer, and 80 at 45K.
- The profiled run 2 above had the splits, so its 92 tok/s is the split state, not the unprofiled one.
- Longest attention buffer with the split: 249 ms, under the sizer's 0.25 s target, which stays as it is.
- The split after the attention keeps the cut state byte-equal (tona-check --prefill 7, 3 rounds) and the oracle at
  29 of 29 top-1.

Decision: for_each_attn_slice (attn_slice.h) runs the slices of every model that uses the sizer (Ministral, Ornith,
Bolt, Granite Docling) and opens the next buffer itself after the last slice; a host test in metal_guards fails when
that part is missing. Check of the other models, binaries before and after, one pair each at 16K, stopped as soon as
the fixed one was not slower:

| Model | Before | After |
|---|---|---|
| Ministral 47K | 94.3 tok/s | 101.2 tok/s |
| Ornith 16K | 495.23 tok/s | 495.67 tok/s |
| Bolt 16K | 195.83 tok/s (load average 8.0) | 198.65 tok/s |

Quiet check: warnings before most runs, other programs 6.1 to 18.2% of the CPU threads, load average 1.1 to 2.7
before the Ministral runs and 3.9 to 11.7 before the last Bolt run; the numbers are a direction for Ornith and Bolt,
not a speed claim.

## Open points

- The gap between wall and GPU time from 77K on (run 1): unexplained, not chased.
- attend_prefill_f16.metal (Inkling, Kolibri) uses two routes the Metal Shading Language Specification 4.1 does not
  describe in section 6.8: `thread_elements()` of a simdgroup matrix, and half times half into a float accumulator
  (Table 6.10 takes one type T for all operands). v5 takes the first route; its check against v4 shows it if a later
  compiler changes the layout behind `thread_elements()`.
