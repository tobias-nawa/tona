# CUDA: Inkling 2 Mini pass width 512 against 1,024, decode and prefill (2026-12-24)

Question: does the wider pass pay for its decode loss?
Decision rule (written before the run): 1,024 pays when the seconds saved in prefill of the typical request (17,000
prompt tokens) exceed the seconds lost in decode of its 1,000-token answer, both at measured rates.

## Plan (written before the run)

- Arms: `TONA_IK_PREFILL_CHUNK` 512 (A) and 1,024 (B), same `--ctx 80000`, drafter on, int8 KV, 4 GiB held by a second
  process, one start per arm, order A B B A.
- Per start: the 8 prompts of the speed set with 100 generated tokens (decode), then one cold prompt of about 17,600
  tokens with one answer token (prefill).
- Stop: a start ends at its last answer or at the first HTTP error or out-of-memory message.

## Results

| Pass width | Context loaded | Expert slots per layer | Decode (tok/s) | Prefill (tok/s) |
|---|---|---|---|---|
| 512 | 79,786 | 79 | 41.79 | 1,107 |
| 1,024 | 78,250 | 73 | 38.10 | 1,498 |

Decode loss of the wider pass: 8.79%, 95% interval [4.56%, 12.83%] over 8 prompts (planner model: 7.2%). Prefill gain:
35% more prompt tokens per second, 4.01 s less for 17,000 tokens. Decode of 1,000 answer tokens takes 2.32 s longer, so the
typical request is 1.69 s faster with 1,024; at 17,000 prompt tokens the break-even is about 1,730 answer tokens.

The step script printed a decode loss of 7.49% from means of 720.45 and 741.81 tok/s. Its decode list also held the
cold 17,600-token prompt (one answer token, 6,000 tok/s), a ninth entry. The table above uses the eight speed prompts
of the same four server logs; the script now skips the longest request.

## Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 cores / 122 threads; GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, PCIe 4.0 x8
- RAM: 396.4 GiB; OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic; driver 580.196.07, CUDA 13.5
- Build `d6ae0af8` (`v1.0.0-rc.8-822-gd6ae0af88d`, `TONA_CUDA_HOST_ROWS` present), Inkling 2 Mini IQ3_S (GSQ-RCO)
- Card: 4 GiB held by a second process
- The farm was stopped for the step (HOLD); 1-minute load average at the start of the step: 1.57 1.81 4.51 at the start of the block.
  `tools/quiet_check.py` was not run around the block: HOLD and the load average stood in for it. The run after the
  block reports "do not measure" because the farm has restarted, so it says nothing about the step.
