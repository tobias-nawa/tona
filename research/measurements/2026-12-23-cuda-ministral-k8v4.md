# CUDA: Ministral 3 KV rows in K8V4 against int8, quality and speed (2026-12-23)

Question: does the packed K8V4 row format (keys 8 bit, values 4 bit, `TONA_MINISTRAL_KV=k8v4`) cost quality, decode speed
or prefill speed on an NVIDIA card against the 8-bit rows (`int8`, the CUDA default of Ministral 3 14B)? Decision rule
(written before the run): the device test is byte-equal to the host rows, the decode NLL of k8v4 minus int8 lies inside
+-0.01 on code and prose, decode is within 3% and prefill within 2% at 16K and 60K prompts: then K8V4 becomes the CUDA
default.

## Plan (written before the run)

- Quality: `test_cuda_ministral3_kv8` (device rows against host rows), then `tona-check` on a 1.9K-token code text and a
  1.7K-token prose text with `TONA_DETERMINISTIC=1`, int8 and k8v4, decode NLL per token compared with `scripts/nll-compare.py`.
- Speed: `scripts/ab.py`, one A B B A (int8, k8v4), no drafter, prompts of 16K and 60K tokens with 300 decoded, `--ctx 65536`,
  farm stopped and the 1-minute load average below 10 before the first start.
- Expected: decode -3 to +3%, prefill -2 to +2% (limits of the plan; the HIP rows of the same format are byte-equal).

## Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 threads; GPU: NVIDIA GeForce RTX 5060 Ti, 16 GB, PCIe 4.0 x8
- RAM: 396 GB; OS: Ubuntu 22.04.5 LTS; driver 580.196.07, CUDA 13.5, g++-14
- Model: Ministral 3 14B Instruct Q4_K_M, weights and KV in VRAM (0 expert slots), build 252cb2f7
- 1-minute load average when the farm was stopped: 9.05 (after 90 s of waiting); farm stopped for 756 s

## Results

Rows: the device test passes (F16 view of 33 positions, format without kernels refused, rows byte-equal to the host rows).

Quality, decode NLL per token, k8v4 minus int8 (95% interval over blocks):

| Text | Tokens | Mean | Interval |
|---|---|---|---|
| Code | 1,914 | -0.0010 | [-0.0042, +0.0021] |
| Prose | 1,914 | +0.0006 | [-0.0044, +0.0057] |

Speed, k8v4 against int8, two rounds A B B A (decode in tok/s, prefill in prompt tokens per second, medians):

| Metric | int8 | k8v4 | k8v4 against int8, mean [95% interval] | Expected |
|---|---|---|---|---|
| Prefill at 16K | 1628.6 | 1633.9 | +0.33% [-0.68, +1.34] | -2 to +2% |
| Decode at 16K | 33.9 | 33.9 | +0.15% [-0.97, +1.26] | -3 to +3% |
| Prefill at 60K | 871.4 | 885.1 | +1.60% [-0.29, +3.49] | -2 to +2% |
| Decode at 60K | 18.2 | 18.4 | +0.78% [-0.12, +1.68] | -3 to +3% |

All four means lie inside the expectation. The interval of prefill at 60K reaches +3.49%, above the +2% limit on the fast
side (two rounds, k8v4 not slower). Without a drafter every pass is one token, so decode tok/s equals the pass rate.

## Needle test and context

One server start per format on an idle card, 60,000-token pool of source files, 40 needles each: int8 hits 40 of 40,
K8V4 hits 40 of 40 (limit: K8V4 misses at most 2 more than int8). The context that the card holds after the weights:

| KV format | Context (tokens) | KV in VRAM (GB) |
|---|---|---|
| int8 | 71,092 | 6.55 |
| K8V4 | 90,306 | 6.47 |

K8V4 holds 27% more context in the same memory.

## Decision

Quality and speed are inside the limits: K8V4 becomes the CUDA default of Ministral 3 (one constant in `kv_platform.h`).

## Limits

Two rounds, one text per kind, one prompt per length. The replies of the two formats differ in text (rounding of the
4-bit values), which the NLL interval measures.
