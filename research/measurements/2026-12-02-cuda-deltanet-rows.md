# DeltaNet state update over several blocks per V head on the CUDA backend (#40)

Question: does the split of the DeltaNet state update (`k_deltanet_128_rows` plus `k_dn_norm_gate_128`, 2, 4 or 8 blocks per V head
instead of one) keep its gain on the current layout of main, and is its output bit-identical to the one-block kernel?
Decision served: ship the split as the default (`TONA_DN_SPLIT=1` selects the one-block kernel) when the output is bit-identical in
the unit test and in the engines, and the Ornith MTP decode gains within the tolerance of the earlier result.

## Plan (written before the run)

| Item | Plan |
|---|---|
| Arms | A = `TONA_DN_SPLIT=1` (the one-block kernel of main, same binary), B = auto split (smallest of 1, 2, 4 that gives two blocks per SM: Ornith 32 V heads and Coder 48 on 36 SMs) |
| Exactness | `test_cuda_deltanet` (state and output bytes, NB 1..8, state-only and full, silu and sigmoid gate, splits 2, 4, 8); `TONA_DETERMINISTIC=1` server token SHA (code workload) of Ornith and Coder, A against B |
| Speed | `tona-server` code workload through `bench_server.py`, Ornith and Coder, MTP on and off, 3 rounds, arm order alternating (AB, BA, AB), 1 cold + 5 warm requests per start, `TONA_DETERMINISTIC=0`; decode tok/s median per cell |
| Expectation | Ornith MTP +2.6 %, Ornith plain 0 %, Coder MTP +0.6 %, Coder plain 0 % (earlier branch, same card; the gain is the bench pass time of width 2 to 8, -0.25 ms at width 4); tolerance 2 points |
| Size | the effect is 2.6 % at 15 samples per cell with a spread of 1.5 % between min and max of a cell; 3 rounds x 2 models x 2 modes x 2 arms x about 2 min = about 50 min on one GPU, the smallest that was enough before |
| Active tooling | none; bench and server on GPU 0 with the other GPU idle |

## Test conditions

```text
### Test conditions

- CPU: AMD EPYC 7742 64-Core Processor, 64 cores / 128 threads
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, 0.0 GiB held by others before the run (two cards; the run uses the first, the other idle)
- RAM: 503.5 GiB, 372.1 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-138-generic (x86_64)
- Driver and toolkit: cuda 13.2, nvcc 13.2, NVIDIA driver 595.104.02
- TONA_* variables: `TONA_BACKEND=cuda` (arm A adds `TONA_DN_SPLIT=1`; the exactness runs add `TONA_DETERMINISTIC=1`, the speed runs `TONA_DETERMINISTIC=0`)
- Load average (1, 5, 15 min): 2.17, 2.19, 2.59
- CPU use by other programs over 0.5 s: 0.0 % of all threads, swap in use 0.0 GiB
- quiet_check.py before and after the runs: ok (2026-12-01 22:37:21) and ok (2026-12-01 22:59:50)
- Models: Qwen3.8-Flash-Next IQ1_M with its MTP head (Coder), Ornith-1.5-35B Q4_K_M
```

## Results

Exactness: `test_cuda_deltanet` ok (state and output bytes equal to the one-block kernel for NB 1..8, state-only and full, silu and
sigmoid gate, splits 2, 4 and 8). Server token SHA, `TONA_DETERMINISTIC=1`, code workload, MTP on: Coder `0b6b8c2f4130b742` with the
split and with `TONA_DN_SPLIT=1`; Ornith `223a8a6908175409` with and without. All four equal, and equal to the values of the earlier run on the old layout.

Speed: server decode, code workload (1 cold + 5 warm requests per start), `TONA_DETERMINISTIC=0`, 3 rounds (arm order AB, BA, AB), median of
the warm requests per start, tok/s; the three starts per cell (min to max of the medians) and their mean. A = `TONA_DN_SPLIT=1`, B = auto split
(Ornith 32 V heads: 4 blocks per head, Coder 48 heads: 2).

| Model | Mode | A (one block) | B (split) | B vs A |
|---|---|---|---|---|
| Ornith | MTP | 170.27 (169.87 to 170.91) | 172.51 (172.41 to 172.59) | +1.3 % |
| Ornith | plain | 123.69 (123.56 to 123.85) | 123.91 (123.75 to 124.02) | +0.2 % |
| Coder | MTP | 81.11 (81.07 to 81.13) | 81.49 (81.47 to 81.52) | +0.5 % |
| Coder | plain | 43.07 (43.06 to 43.08) | 43.05 (43.04 to 43.07) | -0.0 % |

Against the plan (Ornith MTP +2.6 %, Ornith plain 0 %, Coder MTP +0.6 %, Coder plain 0 %; tolerance 2 points): all four cells are inside. Ornith MTP
gains 1.3 % (1.3 points below the earlier +2.6 %): the arms do not overlap (169.87 to 170.91 against 172.41 to 172.59), so the gain is real but
smaller than before; the cause is not isolated (the tree differs from the earlier build in several places). Plain decode does not gain (+0.2 % and 0.0 %, within the spread). Decision: ship, default on, `TONA_DN_SPLIT=1` as the escape.
