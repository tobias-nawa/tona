# CUDA: Inkling 2 Mini prefill chunk 512 against 1,024 with the drafter (2026-12-23)

Question: on an NVIDIA 16 GB card with experts in host memory, is the prefill of a long prompt faster with a pass width
(`TONA_IK_PREFILL_CHUNK`) of 1,024 than with 512, and what does the wider pass cost in context and expert slots?
Decision rule (written before the run): a difference under 5% of the prefill time is none; one server start per arm,
one request each, order A B B A.

## Plan (written before the run)

- Prompt of 20,905 tokens (the text builder's "16K" request), `max_tokens` 1, so the request time is the prefill time.
- Arms: chunk 512 (A) and 1,024 (B), `TONA_KV_FORMAT=int8`, DSpark drafter on, 4 GiB of VRAM held by a second process,
  `--ctx 262144` (the engine lowers it to what the card holds), host ring on (default).
- Stop: the request is one call; an arm ends with its answer or at the first error.
- Expected: B faster than A by an unknown amount; a result inside 5% counts as no difference.

## Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 threads; GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, PCIe 4.0 x8
- RAM: 396 GiB; OS: Ubuntu 22.04.5 LTS, kernel 6.8; driver 580.196.07, CUDA 13.5
- Model: Inkling 2 Mini IQ3_S (GSQ-RCO) with the DSpark Q8_0 drafter; build `1181de9a`
- The farm was stopped for the step (HOLD); 1-minute load average at the start of the step: 1.59. `tools/quiet_check.py` was
  not run around the step; the HOLD and the load average stood in for it.

## Results

| Chunk | Context loaded (tokens) | Expert slots per layer | Pinned host (GB) | Prefill time (s) | Prefill (tok/s) |
|---|---|---|---|---|---|
| 512 | 82,206 | 83 | 3.0 | 20.2, 20.2 | 1,035 |
| 1,024 | 78,622 | 79 | 3.3 | 15.4, 15.4 | 1,357 |

The reply of all four starts has the same hash (`cbe5cfdf7c2118a9`). The wider pass is 24% faster in prefill time
(31% more prompt tokens per second). The cost: 4.4% less context (82,206 to 78,622), 4 expert slots fewer per layer,
and host ring slots of 71.8 instead of 65.3 MiB.

## Decision

Chunk 1,024 on this setup: the prefill gain is far outside the 5% rule and the context cost is 4.4%. Whether the
engine's own choice of the chunk picks 1,024 in this setting is checked separately.
