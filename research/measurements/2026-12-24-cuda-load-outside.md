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

## After

| Model | Conversations | Expert slots per layer | Outside our buffers (MiB) | Free at the full cache (MiB) |
|---|---|---|---|---|
| Ornith 1.5 35B A3B | 2 | - | - | - |
| Bolt 74B A9B | 1 | - | - | - |
| Qwen4 35B A3B | 1 | - | - | - |
| Qwen4 35B A3B | 4 | - | - | - |

`-`: not measured yet.
