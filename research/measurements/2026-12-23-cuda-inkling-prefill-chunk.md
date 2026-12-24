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

## What the wider pass costs at this card

| Quantity | 512 to 1,024 | Source |
|---|---|---|
| Prefill time of 20,905 tokens | 20.2 s to 15.4 s, 24% faster | measured (this step) |
| Context loaded | 82,206 to 78,622, 4.4% less | measured (this step) |
| Context of the planner at the same card (wanted 262,144, no auto) | 93,471 to 89,989, 3.7% less | model (`kv_engine_ctx`, 11,482 MiB free) |
| Decode loss share (`make_decode_loss`: share of the decode time that is the host read) | 0.5876 to 0.6174, 0.0298 added | model |
| Decode rate | 7.2% lower, (1 - 0.6174) / (1 - 0.5876) | model, not measured in this step |

The 0.0298 is a share of the decode time and reads as 3% of the resident rate only near zero loss; at a loss share of
0.59 the same step lowers the rate by 7.2%. The engine prices the lost decode in seconds from the rate
`decode * (1 - loss)` (`pass_tradeoff`), so the choice follows the rate, not the added share.

## Decode cost measured (4 GiB held, 8 prompts, A B B A)

Binary `d6ae0af8` on the same card and model, `--ctx 80000`, drafter on, int8 cache, pass 512 against 1,024 with the
placements the planner picks at each width (79 and 73 expert slots per layer, 79,786 and 78,250 context). Eight
prompts of 100 tokens per start, then one cold prompt of about 17,600 tokens per start. The decode rate is taken from
the eight short requests only; the cold prompt answers one token and is not part of it.

| Quantity | Pass 512 | Pass 1,024 | Result |
|---|---|---|---|
| Decode, tok/s (mean of 8 prompts, two starts each) | 41.79 | 38.10 | 8.79% lower, 95% interval [4.56%, 12.83%] (t = 2.365, n = 8) |
| Prefill of the cold prompt, tok/s | 1,107 | 1,498 | 4.01 s saved on 17,000 tokens |
| Decode seconds for 1,000 answer tokens | 23.93 | 26.25 | 2.32 s lost at the measured rate |
| Same at the upper end of the interval | 23.93 | 27.45 | 3.52 s lost |

The model said 7.2% at the planner placements; the measured value is inside the interval. The first analysis of the run
counted the cold prompt in the decode mean (n = 9, 7.49%, 0.04 s lost) and was wrong: its one-token answer has a
rate of several hundred tok/s. Recomputed from the kept logs without it.

Decision: pass 1,024 pays. It saves 4.01 s of prefill for a typical request of 17,000 prompt and 1,000 answer tokens and
costs 2.32 s of decode, 3.52 s at the upper end of the interval; the margin is 1.69 s (0.49 s at the upper end). The
choice stays while `saved > lost`, which `pass_tradeoff` evaluates from the rates of the card at start.
