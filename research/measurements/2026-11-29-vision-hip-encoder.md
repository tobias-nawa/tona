# HIP tower encoder against the CPU reference (Ornith tower, gfx1200), 2026-11-29 (#46)

## Plan

- Scope: `HipEncoder` (`engine/vision/encoder_hip.hip`, F32 activations, BF16 weights, resident placement) against `encode_ref` (F32 CPU) on the
  same decoded pixels: image `chart-bar-months` (900 x 550 -> 640 x 384), budget 256 tokens, 240 rows x 2048. One image, three timed GPU
  runs after a warm-up. A correctness check; the time is an indication only (the machine was not quiet, see the conditions).
- Expectation: row cosine above 0.9999 and mean relative error below 0.1 %. Source: both sides compute in F32 from the same BF16 weights; the
  only differences are the order of summation and the device `tanh`, `exp`, `sin` and `cos`. The 0.99 / 1 % of the earlier file
  (`2026-11-29-vision-cpu-encoder-vs-llamacpp.md`) is the gap to llama.cpp, which rounds activations to BF16; it is not the bound here.
- Active tooling: none. Unit test `gpu_vision` (tiny tower, F32 weights, resident and streamed placement, 8 x 8 and 32 x 32 pixels).

## Result

| | value |
|---|---|
| row cosine, min / mean | 1.00000 / 1.000000 |
| relative error per row, mean / max | 0.001 % / 0.02 % |
| max absolute difference | 0.0001 |
| GPU encode, 3 runs | 0.400, 0.393, 0.401 s (240 tokens, 960 patches, 27 layers) |
| CPU reference, same image | 5.6 s (16 cores, 32 threads) |
| tower in VRAM (resident) | 883 MB |

The result is inside the expectation. The first version failed (cosine near 0): the wave size of gfx1200 is 32, not 64 (block reductions), and
the position pair (y, x) was swapped in the 2D RoPE; the tiny-tower test found both. The kernels are plain LDS-tiled F32 loops (64 x 64 tile,
no WMMA), so 0.4 s is the floor to beat, not a target: the next step is BF16 WMMA for the four GEMMs and a tiled attention.

## Test conditions

`tools/hw_report.py` (before the run; run on the machine while other jobs were queued, GPU jobs run through `scripts/gpu_queue.py`):
Ryzen 9 9950X, RX 9060 XT (gfx1200, 15.9 GiB), 60.5 GiB RAM, hip 7.16, commit `1a53a8e0` plus the change. `tools/quiet_check.py` warned: load
average 12.0 (lags a minute) and 1.33 GiB of VRAM held by others. A rate from this file is therefore not a speed claim.
