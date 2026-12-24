# Int8 KV planes for Ornith and Bolt on the Mac (2026-12-24)

Plan: K and V of Ornith (10 attention layers and the MTP layer, 2 KV heads of 256) and Bolt (8 layers, 2 KV heads of
128) as int8 planes with one f32 scale per 32 values, the rounding of `models/kv_int8.h`, read by the decode and the
prefill attention directly (`backends/metal/kernels/kv_q8.metal`, `attend_group.metal`, `attend_prefill.metal`).
Expectation from the bytes: 12,672 instead of 22,528 bytes per position for Ornith, 4,608 instead of 8,192 for Bolt,
78% more context in the same memory; quality as AMD and NVIDIA with the same rows; decode at most a few percent
slower at 4K. Checks, in this order: the kernel test, tona-check (oracle, --widths 7, --prefill 7), tona-width-nll f16
against int8 (16K prefill, 2,048 scored tokens each of code.txt and shell.txt), one paired speed run at 4K (3 rounds,
both orders) and 64K (1 round). Active tooling: TONA_DETERMINISTIC=1 for the checks, nothing for the speed runs.

## Kernels (test_kv_q8, random data)

- kvq8_commit writes the bytes and scales of kv8::quantize_vec bit for bit, Ornith and Bolt shapes.
- attend_gpart*_q8 (1 and 3 tokens) and attend_prefill_*_q8 (64 tokens) give the bits of the f32 kernels on the
  read-back values; against the F16 kernel on the values before rounding the largest part differs by 1.9e-2 to
  2.2e-2 of the largest value.

A first version converted the planes of a layer to F16 tiles before each prefill (2,048 bytes per position more for
Ornith); reading the planes in the prefill kernel removed the tiles and gives the prefill the same values as the decode.

## Model checks (TONA_DETERMINISTIC=1, tona-check -n 24 --ctx 4096)

| Model | Oracle top-1 | Worst relative deviation (f16: Ornith 6.41e-2, Bolt 8.46e-5) | --widths 7 | --prefill 7 |
|---|---|---|---|---|
| Ornith | 28 of 28 | 1.56e-1 | 0 of 50 rows differ | max d nll 1.05e-2, 10 of 10 top-1 |
| Bolt | 29 of 29 | 2.07e-2 | 0 of 61 rows differ | max d nll 1.92e-3, 10 of 10 top-1 |

## Quality, f16 against int8 (tona-width-nll --same-width -w 8 -p 16384 -n 2048, scripts/nll-compare.py)

| Model, text | Mean delta(-log p), 95% interval | KL | top-1 equal |
|---|---|---|---|
| Ornith, code | +0.0030 [-0.0017, +0.0079] | 0.0033 [0.0027, 0.0040] | 98.83% |
| Ornith, shell | -0.0017 [-0.0063, +0.0030] | 0.0045 [0.0038, 0.0053] | 98.34% |
| Bolt, code | -0.0002 [-0.0021, +0.0016] | 0.0007 [0.0006, 0.0009] | 99.37% |
| Bolt, shell | -0.0011 [-0.0035, +0.0017] | 0.0012 [0.0008, 0.0017] | 98.97% |

Upper end below 0.01 nats everywhere: pass.

## Speed (tona-bench -d 128, alternating)

| Run | f16 prefill | int8 prefill | f16 decode | int8 decode |
|---|---|---|---|---|
| Ornith 4K, 3 rounds, two runs each | 616.27, 613.69 tok/s | 612.62, 615.18 tok/s | 62.26, 61.94 tok/s | 59.11, 60.34 tok/s |
| Ornith 64K, 1 round | 261.66 tok/s | 257.42 tok/s | 35.18 tok/s | 27.06 tok/s |
| Bolt 4K, 3 rounds | 212.71 tok/s | 212.49 tok/s | 23.78 tok/s | 22.92 tok/s |

- 4K decode: -3.4% (Ornith), -3.6% (Bolt), inside the 10% a short chat may lose for its context.
- Finding, outside the expectation: decode at 64K is 23% slower. From the 4K and 64K pass times the attention takes
  about 12 ms per token with f16 and 21 ms with int8: the int8 decode issues a value load and a scale load per cell and
  lane where f16 issues one, and at depth the kernel waits on loads. Prefill is the same within 1.6%.

Decision: int8 planes are the Mac start for Ornith and Bolt (`models/kv_choice.h ornith_family_rows`), because the
context is worth more than the speed and a short chat stays inside 10%; TONA_KV_FORMAT=f16 brings F16 back. The setup
plans with the same rows: Ornith on 32 GB 247,808 positions instead of 139,264.

## Follow-up: dequantize once per threadgroup

Plan: the 64K finding has a cause in the kernel: the simdgroups of a threadgroup are the Q heads of one KV head
(Ornith 8, Bolt 16) and each converted the same int8 cells, so the conversion ran 8 or 16 times per cell. Change
(`kernels/attend_group_q8.metal`): all threads of the threadgroup write Q8_TILE cells as float(q) * scale into
threadgroup memory, then every simdgroup runs the F16 kernel's blocked softmax on that tile. Expectation: the same
bits as the f32 kernel on the read-back values (test_kv_q8); Ornith decode at 64K within 10% of f16 (target of this
step); 4K unchanged within 2%. Checks: test_kv_q8, a microbenchmark of the 10 attention layers alone (outside the
repo, Ornith shapes, 64K cells, mean of 50 passes), then tona-bench as above: Ornith 64K q8, f16, q8, f16 (1 round
each), Ornith 4K f16, q8, q8, f16 (3 rounds), Bolt 64K f16, q8 (1 round). Active tooling: none for the speed runs.

Microbenchmark, 10 Ornith layers at 64K, ms per pass (f16 8.45; per-simdgroup int8 18.0; no loads at all 5.5):

| Variant | ms |
|---|---|
| per simdgroup: constant scale / 32-bit address / one 8-byte load / integer-to-half trick | 17.0 / 16.1 / 15.3 / 13.4 |
| staged as half, 4 / 8 / 16 / 24 cells | 14.7 / 13.4 / 12.9 / 15.4 |
| staged as f32, 4 / **8** / 12 cells | 12.3 / **11.24** / 13.2 |

At 4K the staged f32 kernel takes 0.99 ms against 0.94 (f16); Bolt at 64K 12.67 against 13.41 ms, at 4K 0.86
against 1.20 ms. test_kv_q8: decode for 1 to 4 tokens per pass (`_m2` to `_m4`) and prefill bit for bit.

| Run | f16 decode | int8 decode | int8 / f16 |
|---|---|---|---|
| Ornith 64K, 1 round, two runs each | 36.61, 35.97 tok/s | 33.05, 33.21 tok/s | -8.7% |
| Ornith 4K, 3 rounds, two runs each | 62.65, 62.35 tok/s | 61.30, 61.53 tok/s | -1.8% |
| Bolt 64K, 1 round | 18.11 tok/s | 19.07 tok/s | +5.3% |

Prefill stays the same within 3% (Ornith 64K 251.04 and 258.99 against 257.70 and 260.85 tok/s). Result inside the
expectation: 64K -8.7% instead of -23%, 4K -1.8% instead of -3.4%. Bolt with 16 Q heads per KV head gains most and
is faster than f16 at 64K, because it reads 9/16 of the bytes once conversion is no longer repeated.

What still limits Ornith at 64K: the tile costs two threadgroup barriers per 8 cells and 16 KB of threadgroup memory,
which halves the threadgroups a core holds; the loads-free floor of 5.5 ms against 11.24 ms says the kernel still
waits on memory and the barriers, not on arithmetic. Larger tiles lose occupancy (12 cells: 13.2 ms), double
buffering did not help (13.8 ms with half tiles).

Quiet checks of the follow-up: ok before 6 of 10 runs, warnings with other programs at 5.0 to 18.5% of the CPU
threads before 4, one "do not measure" (35.3%) before the second Ornith 64K f16 run, whose 35.97 tok/s is within 2%
of the first; load average 1.00 to 2.04 before the runs. Commit: `44406009c` with the change.

### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1 min) before the runs: 5.91 before the checks, 1.35 to 4.31 before the speed runs
- sandbox: no
- Commit: `a1f6fbd02` with the change
- Quiet check before the checks: warning (other programs 9.1% of the CPU threads, load average 5.91); before the
  speed runs: warnings, other programs 5.4 to 12.9% of the CPU threads, load average up to 3.71
