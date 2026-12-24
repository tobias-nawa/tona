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
