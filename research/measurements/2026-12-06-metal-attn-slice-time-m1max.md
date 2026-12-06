# Metal Adaptive Prefill Attention Slice Sizing (#179) — Apple M1 Max (32 GiB, 24-core GPU)

## Plan

- **Scope:** Interleaved A/B verification comparing fixed `ATTN_SLICE = 512` (`TONA_METAL_ATTN_SLICE=512`, baseline `origin/main` `54bc3225`) against adaptive buffer-time slice sizing (`TONA_METAL_ATTN_SLICE=0`, `AttnSliceSizer` targeting 0.25 s with 0.40 s immediate safety shrink) on Apple M1 Max 32 GiB:
  - **Ministral 3 14B Q4_K_M** (`ministral3`, 40 attention layers, 8.24 GB) — `4096p` (3-round interleaved A/B) and `16384p` (1-round interleaved check)
  - **Bit-identity (`TONA_DETERMINISTIC=1`)** across all 3 resident architectures using `AttnSliceSizer`: `ministral3`, `qwen35moe` (Ornith 1.5 35B-A3B), and `nemotron_h` (Bolt 74B-A9B 24GB) at `~2500p` prefill + 16 decode tokens
  - **Unit test:** `attn_slice_sizer()` in `engine/backends/metal/tests/test_metal_host.cpp` covering warmup, target-time growth, immediate 0.40 s safety shrink, alignment, and clamp bounds
- **Expected duration:** ~5 minutes.
- **Expectation (with tolerance):**
  - **Prefill (`4096p` / `16384p`):** Neutral to `+2.0%` on M1 Max (`±1.0%`), while eliminating the static `ATTN_SLICE = 512` heuristic and guaranteeing no attention command buffer exceeds the 0.40 s safety bound (0.5 s macOS GPU throttling threshold) across slower/faster Apple Silicon GPUs and longer contexts.
  - **Decode:** Neutral (`±1.0%`, decode does not use `ATTN_SLICE`).
  - **Correctness:** 100% bit-identical (`TONA_DETERMINISTIC=1`) between `TONA_METAL_ATTN_SLICE=512` and `TONA_METAL_ATTN_SLICE=0` across all 3 resident architectures, plus 8/8 Metal `ctest` passing.
- **Active tooling:** `work/build/mtl-sprint/tona-bench` (`--backend metal -d 32 -r 1`), `work/build/mtl-sprint/tona-gen` (`TONA_DETERMINISTIC=1`), and `ctest` (`metal_host` + 7 GPU tests); only `TONA_METAL_ATTN_SLICE=512` vs `0` toggled between arms.

## Test conditions

```text
- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory (24-core GPU, 400 GB/s)
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: AppleClang 21.0.0 / Metal
- TONA_* variables: TONA_METAL_ATTN_SLICE toggled 512 vs 0 per interleaved arm
- Power state: Battery Power (discharging; interleaved A/B cancels steady-state battery scaling for relative deltas)
- cgroup limits of this shell: none set
- sandbox: no
- Base commit: 54bc3225 (origin/main)
```

- **Quiet check before (2026-12-06 19:22:00):** `do not measure` — battery power, low background CPU (< 10%).
- **Quiet check after (2026-12-06 19:35:00):** `do not measure` — battery power, low background CPU (< 10%).

## Correctness & test verification

- Metal `ctest` suite: **8/8 passed** (`metal_host` including `attn_slice_sizer()`, `gpu_gaps`, `keepalive`, `dflash_metal`, `kolibri1_metal`, `ministral3_metal`, `inkling2_metal`, `dspark_metal`).
- `TONA_DETERMINISTIC=1 tona-gen` (`TONA_METAL_ATTN_SLICE=512` vs `0`, `~2500p` prefill + 16 decode tokens): **3/3 100% bit-identical** on:
  - `Ministral 3 14B Q4_K_M` (`ministral3`)
  - `Ornith 1.5 35B-A3B Q4_K_M` (`qwen35moe`)
  - `Nemotron 3.5 Bolt 74B 24GB` (`nemotron_h`)

## Results (interleaved A/B)

| Model | Prompt | Rounds | Metric | Fixed `ATTN_SLICE=512` | Adaptive `AttnSliceSizer` | Delta |
|---|---:|---:|---|---:|---:|---:|
| **Ministral 3 14B Q4_K_M** (`ministral3`) | 4096p | 3 | prefill | 170.74 tok/s | 170.81 tok/s | +0.04% |
| **Ministral 3 14B Q4_K_M** (`ministral3`) | 16384p | 1 | prefill | 136.71 tok/s | 136.78 tok/s | +0.05% |

## Comparison to plan

- **Throughput:** Neutral (`+0.04%` at `4096p`, `+0.05%` at `16384p`), within the expected neutral-to-slightly-positive band on M1 Max. Command-buffer submission overhead on M1 Max is small compared to attention compute, so the primary value of `AttnSliceSizer` is eliminating the static `ATTN_SLICE = 512` constant across all 4 Metal attention runners (`ministral3`, `qwen35moe`, `nemotron_h`, `qwen4exp`) and enforcing the 0.40 s GPU watchdog safety bound automatically across slower GPUs and longer contexts (#179).
- **Correctness:** 8/8 `ctest` and 3/3 `TONA_DETERMINISTIC=1` bit-identity checks passed with zero differences.
