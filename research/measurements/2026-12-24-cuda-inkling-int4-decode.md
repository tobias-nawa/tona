# CUDA: Inkling 2 Mini decode with int4 against int8 KV (2026-12-24)

Question: does int4 KV cost decode against int8 on this build?
Decision rule (written before the run): the whole 95% interval of the change lies above -2.9%.

## Plan (written before the run)

- Arms: `TONA_KV_FORMAT=int8` and `int4`, drafter on, host rows staged, 4 GiB held, one start per arm, order A B B A, the
  8 prompts of the speed set with 100 generated tokens, paired by prompt. The engine's "loaded" line must name the asked
  format (the script stops with exit 11 otherwise).
- Stop: after the first pair, when the interval lies on one side of -2.9%.

## Results (decode)

| KV | Context loaded | Expert slots per layer | Decode (tok/s) | ms per pass | Tokens per pass |
|---|---|---|---|---|---|
| int8 | 89,886 | 77 | 39.33 | 53.3 | 2.10 |
| int4 | 142,265 | 77 | 39.76 | 55.2 | 2.20 |

int4 against int8: +1.1%, 95% interval [-2.1%, +4.3%], paired over 8 prompts. The test stopped after the first pair
because the interval lies above the limit. The ms per pass are shown beside the decode rate; the decode rate decides.

## Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 cores / 122 threads; GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, PCIe 4.0 x8
- RAM: 396.4 GiB; OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic; driver 580.196.07, CUDA 13.5
- Build `d6ae0af8` (`v1.0.0-rc.8-822-gd6ae0af88d`, `TONA_CUDA_HOST_ROWS` present), Inkling 2 Mini IQ3_S (GSQ-RCO)
- Card: 4 GiB held by a second process
- The farm was stopped for the step (HOLD); 1-minute load average at the start of the step: 1.65 1.68 3.02 (int8 arm), 1.83 1.75 2.82 (int4 arm).
  `tools/quiet_check.py` was not run around the block: HOLD and the load average stood in for it. The run after the
  block reports "do not measure" because the farm has restarted, so it says nothing about the step.
