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
