# CUDA: Inkling 2 Mini prefill with the host ring on against off (2026-12-24)

Question: what does the host expert ring bring in prefill of a long prompt?
Decision rule (written before the run): a difference under 5% of the prefill time is none.

## Plan (written before the run)

- Prompt of 20,905 tokens (the text builder's "16K" request), `max_tokens` 1, so the request time is the prefill time.
- Arms: `TONA_IK_HOST_RING=1` (A) and `0` (B), `TONA_KV_FORMAT=int8`, 4 GiB held, one start per arm, order A B B A.
- Stop: the request is one call; an arm ends with its answer or at the first error (timeout 900 s on the request).

## Results (prefill)

| Ring | Context loaded | Expert slots per layer | Pinned host (GB) | Prefill time (s) | Prefill (tok/s) |
|---|---|---|---|---|---|
| on | 117,367 | 83 | 3.0 | 15.6, 15.8 | 1,331 |
| off | 118,163 | 84 | 2.9 | 40.7, 41.1 | 511 |

The reply of all four starts has the same hash (`cbe5cfdf7c2118a9`). The ring cuts the prefill time by 61%. The cost
is 0.7% of the context and one expert slot per layer. The engine measured a host link of 14.1 GB/s and a direct read of
12.9 GB/s at start.

## Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 cores / 122 threads; GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, PCIe 4.0 x8
- RAM: 396.4 GiB; OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic; driver 580.196.07, CUDA 13.5
- Build `d6ae0af8` (`v1.0.0-rc.8-822-gd6ae0af88d`, `TONA_CUDA_HOST_ROWS` present), Inkling 2 Mini IQ3_S (GSQ-RCO)
- Card: 4 GiB held by a second process
- The farm was stopped for the step (HOLD); 1-minute load average at the start of the step: 1.57 1.81 4.51.
  `tools/quiet_check.py` was not run around the block: HOLD and the load average stood in for it. The run after the
  block reports "do not measure" because the farm has restarted, so it says nothing about the step.
