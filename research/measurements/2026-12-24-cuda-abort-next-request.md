# CUDA: seconds until the next request after a client drops a 60K-token prompt (2026-12-24)

Question: does an abandoned long prompt block the next request?
No threshold was set for this repeat; it records the times of the previous build again.

## Plan (written before the run)

- `tools/kv_session_probe.py abort`: a client disconnects 5 s into a prompt of about 60,000 tokens; the time of a small
  request before (steady), right after (next) and one more after is recorded. One run per model, no VRAM held.
- Stop: the probe ends after the third small request.

## Results (request time, s)

| Model | Prompt tokens | Steady | Next after the abort | After that |
|---|---|---|---|---|
| Inkling 2 Mini IQ3_S, drafter | 59,585 | 0.19 | 0.66 | 0.04 |
| Ornith 1.5 35B A3B | 60,585 | 0.30 | 0.35 | 0.02 |

One run per model, so there is no spread.

## Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 cores / 122 threads; GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, PCIe 4.0 x8
- RAM: 396.4 GiB; OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic; driver 580.196.07, CUDA 13.5
- Build `d6ae0af8` (`v1.0.0-rc.8-822-gd6ae0af88d`, `TONA_CUDA_HOST_ROWS` present), Inkling 2 Mini IQ3_S (GSQ-RCO)
- Card: idle (nothing held)
- The farm was stopped for the step (HOLD); 1-minute load average at the start of the step: 1.57 1.81 4.51 (block start; later steps at 1.6 to 1.8).
  `tools/quiet_check.py` was not run around the block: HOLD and the load average stood in for it. The run after the
  block reports "do not measure" because the farm has restarted, so it says nothing about the step.
