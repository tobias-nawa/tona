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
| Ornith 1.5 35B A3B | 2 | 2 | 128 | 50 counted (weights +40) | 842 by plan, 768 lowest over a 254K fill |
| Bolt 74B A9B | 1 | 1 | 118 | 145 (weights 33, runner 9, drafter and prefill 103) | 642 to 650 |
| Bolt 74B A9B | 1 | 2 | 116 | 145 counted | 798 after the load, 760 lowest |
| Qwen4 35B A3B | 1 | - | - | - | - |
| Qwen4 35B A3B | 4 | 1 | 74 | 230 (weights +37, runner +193) | 638 after the load, 594 lowest |
| Qwen4 35B A3B | 4 | 2 | 71 | 230 counted | 920 after the load |

The answer is the same on both starts of a model (same deterministic sha, Ornith `1dd5fa9ca2052e06`, Bolt
`7d4bed20979c30d0`). The Ornith weights step fell from 329 to 39 MiB outside our buffers with one allocation for the
weights, and the first start keeps 129 slots per layer and ends at the reserve (770 against 768 MiB). The Bolt drafter
arena wins 14 of 117 MiB; the other 103 sit in the same step (the LiLiCorr scorer, the scratch buffers, kernel modules),
so Bolt's first start still ends 118 to 126 MiB below its base reserve of 768 MiB, and its second start counts 145 MiB
and gives up 2 slots per layer.

`-`: not measured yet.

### The four-conversation Qwen4 start

RTX 5060 Ti 16 GB, Qwen4 35B A3B Q4_K_M with its MTP drafter, `TONA_SEQS=4` (four conversations as the setup plans them),
`TONA_CTX_AUTO=1`, context 262144, an empty calibration folder of its own (`TONA_START_CALIB_DIR`), `TONA_DETERMINISTIC=1`,
prompts of 2K tokens, build `4e1d13a0`.

- Start 1 stores what the driver takes outside our buffers: KV int8 4.25 GB in VRAM, 74 expert slots per layer, 28.6 GB
  pinned. VRAM steps: weights 8,449 MiB (+37 outside), runner 6,395 MiB (+193 outside), prefill 0. Plan: 14,939 MiB planned,
  14,844 MiB allocated, difference -95 MiB. 638 MiB free after the load, 130 MiB below the 768 MiB reserve, because the 230 MiB
  outside are known only from the second start on; lowest free 594 MiB. Decode 59.4 tok/s at a 2K prompt (2.00 tokens per pass).
- Start 2 counts the stored 230 MiB ("230 MiB outside our buffers counted from an earlier start of this model"): 71
  expert slots per layer (3 fewer), 28.7 GB pinned, weights 8,247 MiB, 14,703 MiB planned, 14,608 MiB allocated, difference
  -95 MiB, 920 MiB free after the load (reserve 768 MiB kept). Decode 59.2 tok/s (2.00 tokens per pass). The answer is the
  same as in start 1 (sha `d2e78748d5ff1928` in both).
- Fill with one conversation: 100,009 prompt tokens cold in 175.6 s (569 tok/s prefill), first answer of 6 tokens, no
  out-of-memory. Lowest free memory 856 MiB over the whole second start (limit 670 MiB; 466 MiB before the change on `a2a6362b`
  with the same four conversations). No "arena of ... allocated alone" line and no "CUDA drafter: arena of" line.

The decode figures are per request at a 2K prompt; the fill rate is prefill.

### The full cache and the speed on the Ornith start

Both on the RTX 5060 Ti 16 GB, Ornith 1.5 35B A3B Q4_K_M, `TONA_SEQS=1`, setup-style start (`TONA_CTX_AUTO=1`, context
262144), build `4e1d13a0` (`v1.0.0-rc.8-931-g4e1d13a05f`) against build `9cc2a80e` (`v1.0.0-rc.8-906-g9cc2a80e04`, before
the change) and, for the fill, the earlier real run on `a2a6362b` (`v1.0.0-rc.8-888`).

- Fill of the whole cache: 254,220 prompt tokens cold in 454.1 s (560 tok/s prefill), the first answer came, no
  out-of-memory. Lowest free memory over the whole start 768 MiB (samples every second; the engine reserve is
  768 MiB); on `a2a6362b` the same fill went down to 398 MiB. The second start counted the stored value ("49 MiB outside
  our buffers counted from an earlier start of this model") and kept 128 expert slots per layer (129 at the first start).
  The weights step is +39 to +40 MiB (was +329).
- Speed pair, `TONA_DETERMINISTIC=1` on both sides, whole card, the same 2K prompt, 2 requests of 300 tokens per start,
  4 alternating pairs: decode at the 2K prompt 103.46 tok/s old and 103.89 tok/s new, new/old 1.0042 (95% interval
  0.9840 to 1.0247); time per pass 18.68 ms old and 18.60 ms new; the same answer (sha `afdcf91a28b03e82`) on all 8
  starts, 1.98 tokens per pass.
- Speed pair without `TONA_DETERMINISTIC`, 3 requests of 300 tokens per start, 6 pairs: decode 100.97 tok/s old and
  99.61 tok/s new, new/old 0.9864 (0.9532 to 1.0207); time per pass 19.72 ms and 20.00 ms, speed per pass 0.9858
  (0.9593 to 1.0130). The spread comes from the tokens per pass between starts (1.90 to 2.08), so the deterministic
  pair decides.

All decode figures are per request at the 2K prompt; the fill rate is prefill.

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
