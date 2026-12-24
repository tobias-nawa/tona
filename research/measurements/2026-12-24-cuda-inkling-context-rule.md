# CUDA: Inkling 2 Mini decode at the planned context against 65,536 (2026-12-24)

Question: with the host rows on, does the larger context of the plan cost decode speed?
Decision rule (written before the run): the whole 95% interval of the decode loss lies at or below 2.9%.

## Plan (written before the run)

- Arms: context 65,536 (A) and 116,069 (B, the planned value), `TONA_KV_FORMAT=int8`, DSpark drafter on, one start per arm,
  order A B B A, the 8 prompts of the speed set with 100 generated tokens each; paired by prompt.
- Stop: a request ends at its answer; the step ends after the fourth start or at the first HTTP error.
- Expected: no loss beyond 2.9%.

## Results (decode, mean of 8 prompts)

| Context | KV int8 in VRAM (GB) | Expert slots per layer | Decode (tok/s) |
|---|---|---|---|
| 65,536 (A) | 1.21 | 128 | 78.96 |
| 116,069 (B) | 2.14 | 128 | 81.89 |

Loss of B against A: -3.79% (a gain), 95% interval [-6.58%, -1.07%]. The rule holds.

## Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 cores / 122 threads; GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, PCIe 4.0 x8
- RAM: 396.4 GiB; OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic; driver 580.196.07, CUDA 13.5
- Build `d6ae0af8` (`v1.0.0-rc.8-822-gd6ae0af88d`, `TONA_CUDA_HOST_ROWS` present), Inkling 2 Mini IQ3_S (GSQ-RCO)
- Card: idle (15,848 MiB free before the step)
- The farm was stopped for the step (HOLD); 1-minute load average at the start of the step: 1.57 1.81 4.51 (5 and 15 min averages after a build).
  `tools/quiet_check.py` was not run around the block: HOLD and the load average stood in for it. The run after the
  block reports "do not measure" because the farm has restarted, so it says nothing about the step.
