# CUDA: first token of a resumed agent request from the SSD against a cold prompt (2026-12-24)

Question: does the checkpoint on the SSD give an agent request its first token within seconds?
Decision rule (written before the run): time to first token of request 2 is the number that decides, not ms per pass.

## Plan (written before the run)

- `proof_agent_normal.sh` with `CTX=65536` and a system part of 4,500 words: request 1 builds the checkpoint, request 2
  has the same system part; a cold run of the same prompt gives the reference time and the reference answer.
- Inkling with the DSpark drafter, Ornith without; one run per model.
- Stop: the script ends after request 2 and the cold run, or at the first error.

## Results

| Model | Prompt tokens | Reused from the SSD | First token, request 2 (s) | Cold (s) |
|---|---|---|---|---|
| Inkling 2 Mini IQ3_S, drafter | 27,024 | 27,013 | 2.03 | 17.13 |
| Ornith 1.5 35B A3B | 35,045 | 35,025 | 1.74 | 38.49 |

Request 2 computes 11 and 20 tokens; the SSD read takes 1.83 s and 0.93 s. The answer after the reuse equals the cold
answer for both models. One run per model, so there is no spread.

## Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 cores / 122 threads; GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, PCIe 4.0 x8
- RAM: 396.4 GiB; OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic; driver 580.196.07, CUDA 13.5
- Build `d6ae0af8` (`v1.0.0-rc.8-822-gd6ae0af88d`, `TONA_CUDA_HOST_ROWS` present), Inkling 2 Mini IQ3_S (GSQ-RCO)
- Card: idle (nothing held)
- The farm was stopped for the step (HOLD); 1-minute load average at the start of the step: 1.57 1.81 4.51 (block start).
  `tools/quiet_check.py` was not run around the block: HOLD and the load average stood in for it. The run after the
  block reports "do not measure" because the farm has restarted, so it says nothing about the step.
