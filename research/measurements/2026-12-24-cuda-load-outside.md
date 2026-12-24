# CUDA: device memory a load takes outside the engine's buffers, before and after the weight arenas (2026-12-24)

Question: does one allocation for the weights (Ornith) and for the drafter (Bolt) win back the memory the driver takes
per `cudaMalloc`, and does the memory left at the full cache reach the reserve?

## Plan (written before the run)

- Per family one load with no prompt on the idle 16 GB card, the load lines `VRAM step (...)` and `VRAM plan (...)` of the
  build before the arenas (`9cc2a80e`) and of the build with them. Ornith with the same two conversations as before.
- Expectation: outside bytes under 40 MiB for Ornith (329 before), Bolt (161) and Qwen4 (69 and 230); free memory with the
  whole cache at or above the reserve (768 MiB headless) less the CUDA graphs (about 98 MiB at the first requests);
  Ornith gains about 5 expert slots per layer (329 MiB over 1.7 MiB per slot and layer times 40 layers).
- Same deterministic answer (`TONA_DETERMINISTIC=1`, same prompt) as before the arenas.
- Stop: the load ends, the lines are read, one answer of 24 tokens; no longer run.
- Second start of each model: the stored value (`start-calibration/outside-vram.txt`) is counted; the plan line says so.

## Before (build `9cc2a80e`, idle card, 15,712 MiB free before the load)

| Model | Conversations | Expert slots per layer | Outside our buffers (MiB) | Free at the full cache (MiB) |
|---|---|---|---|---|
| Ornith 1.5 35B A3B | 2 | 129 | 336 (weights step 329) | 496 |
| Bolt 74B A9B | 1 | 118 | 161 (drafter and prefill step 117, weights 33) | 642 |
| Qwen4 35B A3B | 1 | 108 | 69 | 740 |
| Qwen4 35B A3B | 4 | 74 | 230 | 466 |

## After (build `4e1d13a0`, idle card)

One load per row, a 24-token answer after the first start of each model; start 2 is the next start of the same model, which
counts the stored value.

| Model | Conversations | Start | Expert slots per layer | Outside our buffers (MiB) | Free at the full cache (MiB) |
|---|---|---|---|---|---|
| Ornith 1.5 35B A3B | 2 | 1 | 129 | 48 (weights 39, runner 9) | 770 |
| Ornith 1.5 35B A3B | 2 | 2 | 128 | 50 counted (weights +40) | 842 by plan |
| Bolt 74B A9B | 1 | 1 | 118 | 145 (weights 33, runner 9, drafter and prefill 103) | 642 to 650 |
| Bolt 74B A9B | 1 | 2 | 116 | 145 counted | 798 after the load, 760 lowest |
| Qwen4 35B A3B | 1 | - | - | - | - |
| Qwen4 35B A3B | 4 | - | - | - | - |

The answer is the same on both starts of a model (same deterministic sha, Ornith `1dd5fa9ca2052e06`, Bolt
`7d4bed20979c30d0`). The Ornith weights step fell from 329 to 39 MiB outside our buffers with one allocation for the
weights, and the first start keeps 129 slots per layer and ends at the reserve (770 against 768 MiB). The Bolt drafter
arena wins 14 of 117 MiB; the other 103 sit in the same step (the LiLiCorr scorer, the scratch buffers, kernel modules),
so Bolt's first start still ends 118 to 126 MiB below its base reserve of 768 MiB, and its second start counts 145 MiB
and gives up 2 slots per layer.

`-`: not measured yet.

### Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 cores / 122 threads
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM
- RAM: 396.4 GiB
- OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic (x86_64)
- Driver and toolkit: cuda 13.0, NVIDIA driver 580.196.07
- Build `4e1d13a0` (`v1.0.0-rc.8-931-g4e1d13a05f`)
- `tools/hw_report.py` and `tools/quiet_check.py` at 2026-12-24 05:01:38 (farm clock), on the machine that ran these starts (taken
  separately from the starts, not at their time): 11.0 GiB of the VRAM held by other programs of the same queue, 6.1 % of the CPU threads in
  use by other programs, load average 9.4 / 11.4 / 8.8; quiet_check warned "do not measure". The memory figures above are
  differences of the card's free memory within one process start, which the other programs' constant hold does not change.
