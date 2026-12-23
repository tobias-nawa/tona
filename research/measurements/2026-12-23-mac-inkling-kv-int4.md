# Mac: Inkling 2 Mini with the packed 4-bit KV cache on Metal (K4V4), 2026-12-23

Apple M1 Max, 32 GB, Inkling 2 Mini IQ3_S, Metal backend. The format and its quality on the reference are in
[2026-12-23-kv4-packed.md](2026-12-23-kv4-packed.md); this file covers the Metal write and read paths
(`kernels/inkling_kv.metal`, `TONA_INKLING_KV=int4`) and what they were checked against.

## Plan (written before the runs)

Active tooling: `TONA_DETERMINISTIC=1` in stages 1 and 2; `TONA_INKLING_KV` per arm; no profiler; servers on a free
test port with `HOME` under `work/tmp/`.

### Stage 1: bytes and kernels (no model)

- `test_ink_kv_row`: the commit kernel writes two positions of the golden K and V (2 KV heads, hd 64) over a filled
  buffer, with all 32 lanes active; the bytes must equal `kRowK8V8` and `kRowK4V4` of
  `engine/models/tests/kv_row_golden.h`. Both GPU read paths (four values at a time for prefill and the decode tile,
  one value for the decode tail) must return `kv8::read_value` of the host for every value.
- Real model: `tona-check` widths (1 and 2 slots) and prefill cuts with `TONA_INKLING_KV=int4`. Expected: 0 rows not
  bit-identical and identical prefill cuts, as for int8.
- The mini model has no int4 run against the oracle: on its random weights 15 levels move the logits by a relative
  1.4 (int8 against int4 in both directions: 25 to 27 of 64 top-1), so top-1 cannot tell a right row from a wrong
  one. The row is proven by the bytes above and by the NLL below.

### Stage 2: quality, int4 (B) against int8 (A), teacher-forced

- `tona-width-nll --same-width -w 4 -n 4096 --ctx 4608 --seq`, texts `work/quality/code.txt` and
  `work/quality/text.txt`; noise line: int8 against int8 with A at width 1 and B at width 4.
- Scored from position 30, block bootstrap (64-token blocks, 4,000 draws, seed 1). Mean of -log p B minus A in nats.
- Bound: mean within 0.01 nats. Expectation from the reference probe (P3, K4V4 against int8): code +0.0006, prose
  -0.0002, CI half-width about 0.005; the Metal row holds the same values, so within about +-0.006. Noise line: within
  +-0.002 (two prefill widths of the same format).

### Stage 3: answers and decode speed

- Server, one 4K and one 16K code prompt (summary, 128 tokens), int8 and int4 alternating, 3 pairs per length, a fresh
  server per run. Decode tok/s from the server's request line.
- Expectation: answers sensible in both formats. Decode: Inkling attends with a 512-token window in local layers and
  over all positions in the global ones; int4 reads 80 instead of 144 bytes per head vector and unpacks with
  `extract_bits`. At 4K the KV read is a small share: -1% to +2%; at 16K 0 to +5%. Bound: int4 at most 2% slower.

### Stage 4: a cache of the other format

- Mini Inkling, server with `TONA_PROMPT_CACHE`: a file written with int8 is not read by an int4 server (0 matching,
  answer equal to a fresh computation), and a file written with int4 is read by the next int4 server.

## Results

### 1. Bytes and kernels

- `test_ink_kv_row`: the written bytes of both positions equal `kRowK8V8` and `kRowK4V4`, with all 32 lanes active;
  both read paths return the host value for every value. `inkling2_metal` (int8 against the oracle) and `metal_host`
  pass on the same build.
- Real model, `TONA_DETERMINISTIC=1 tona-check ... -n 24 --ref 6 --widths 42 --prefill 7` (code prompt):

| KV | Top-1 against the oracle | Widths, 1 slot / 2 slots | Prefill against decode, max abs d nll |
|---|---:|---|---:|
| int8 | 6/6 | 0 of 85 rows | 0.011 |
| int4 | 6/6 | 0 of 85 / 0 of 161 rows | 0.039 |

The oracle runs int8 rows in both lines, so its deviation is no measure of int4 (7.3e-2 against 3.2e-2); the
quality measure is stage 2.

### 2. Quality

`TONA_DETERMINISTIC=1`, 4,096 tokens per text, scored from position 30 (4,074 tokens).

| Text | int4 against int8, same width [95% CI] | int8 against int8, widths 1 and 4 |
|---|---:|---:|
| code (`code.txt`) | -0.0013 [-0.0072, +0.0044] | +0.0000 [+0.0000, +0.0000] |
| prose (`text.txt`) | -0.0050 [-0.0100, -0.0002] | +0.0000 [+0.0000, +0.0000] |

Read against the plan: both means are inside the 0.01 bound and inside the expected +-0.006. The prose interval ends
just below zero (int4 slightly better), which is within what the reference probe saw (-0.0002 with a half-width of
0.005). The noise line is exactly zero: with `TONA_DETERMINISTIC=1` the pass widths are bit-identical by contract, so
it shows the contract, not run-to-run noise; the bootstrap interval is the noise measure here.

### 3. Answers and decode speed

Server, a fresh one per run, 128 output tokens, decode tok/s from the request line, int8 and int4 alternating.

| Prompt | int8 decode, median (range) | int4 decode, median (range) | int4 against int8 |
|---|---:|---:|---:|
| 4K (3,784 tokens) | 25.30 (25.30 to 25.30) | 25.50 (25.10 to 25.50) | +0.8% |
| 16K (16,008 tokens) | 22.20 (22.10 to 22.20) | 21.90 (21.60 to 21.90) | -1.4% |

Prefill of the same runs (seconds from the request line, median of 3; int8 r1 at 4K took 15.2 s, the first run
after the build, the median is 13.1 s either way):

| Prompt | int8 prefill, median (range) | int4 prefill, median (range) | int4 against int8 |
|---|---:|---:|---:|
| 4K | 13.1 s (13.0 to 15.2), 289 tok/s | 13.1 s (13.1 to 13.1), 289 tok/s | 0.0% |
| 16K | 58.5 s (58.5 to 58.5), 274 tok/s | 58.7 s (58.6 to 58.7), 273 tok/s | -0.3% |

The longest prompt that ran with int4 is 16,008 tokens (and 22,220 tokens with int8 in the rc.9 server check);
nothing above 16K was run with int4, so the 4-bit rows are not measured at long context on the Mac.

Read against the plan: both inside the expectation and the 2% bound. The 128 tokens of these runs were all thinking
(Inkling answers after its reasoning), so the answers were checked in a separate run with room for 1,500 tokens: at
4K and 16K both formats give a correct summary of the code (the CLI entry point, its commands, the tools).

### 4. A cache of the other format

Server with `TONA_PROMPT_CACHE`, `TONA_DETERMINISTIC=1`; per format two requests with a common start, so the branch
point goes to the SSD; then a server of the other format, then the same format again.

| Model | int8 file, int4 server | int4 file, next int4 server | int8 file, next int8 server |
|---|---:|---:|---:|
| Inkling (real, 30,000 characters) | 0 cached tokens | 10,920 cached | 10,920 cached |
| Inkling (mini) | 0 cached | 6,129 cached | 6,129 cached |

## Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads; GPU: Apple M1 Max, 32.0 GiB unified memory; RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64); no toolkit; no `TONA_*` variables set in the shell
- Battery 100%, on power
- Quiet check before and after the timed runs (stage 3): warning, other programs use 10.1% to 10.3% of all CPU
  threads, load average 7.8 to 9.1. The spread of the pairs (at most 0.4 tok/s) is below the difference the 2% bound
  allows (0.44 tok/s at 22 tok/s).
