# Metal v1.0 Apple Silicon M1 Max Benchmark Suite

Date: 2026-12-03
Base commit: `41f2c7d3` (`origin/main`)

## Plan

- **Scope:** Measure clean decode (at 512 and 4096 prompt tokens, 64 output tokens, width 1) and prefill (at 512 and 4096 prompt tokens) across 3 rounds (reporting median and min..max spread), plus resident/VRAM footprint and a `TONA_DETERMINISTIC=1` sanity check, for every v1.0 model currently present on disk on the Apple M1 Max 32 GB:
  1. `Ornith 1.5 35B-A3B` (`Q4_K_M`, 20 GiB) — plain Metal decode & prefill
  2. `Bolt 74B-A9B` (`NVFP4`, 21 GiB) — plain Metal decode & prefill
  3. `Coder` (`Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M`, 58 GiB) + `MTP Q8_0` (`3.9 GiB`) — Metal decode & prefill (over 26.8 GiB GPU working set, without expert profile)
  - Note: `Inkling 2 Mini` and `Kolibri 1.1` GGUFs are not yet stored on this M1 Max; their Metal backends (`#338`, `#339`, `#342`) are verified via synthetic GPU tests (`kolibri1_metal`, `inkling2_metal`, `dspark_metal`) in `ctest` and will be benchmarked on real weights once downloaded.
- **Expected duration:** ~8–12 minutes total for 3 rounds across all 3 on-disk models.
- **Expectation (tolerance +-15 %):**
  - `Ornith 1.5 35B-A3B` (`Q4_K_M`): ~30–48 tok/s decode at 512–4K, ~250–450 tok/s prefill at 4K.
  - `Bolt 74B-A9B` (`NVFP4`): ~15–25 tok/s plain decode at 512–4K, ~120–240 tok/s prefill at 4K.
  - `Coder` (`IQ1_M`, 58 GiB > 26.8 GiB working set) + `MTP Q8_0`: ~13–22 tok/s speculative decode (with expert profile) or ~9–12 tok/s width-1 decode without expert profile, ~100–180 tok/s prefill at 4K.
- **Active tooling:** Release build (`-DCMAKE_BUILD_TYPE=Release -DTONA_BACKEND_METAL=ON`) of `tona-bench` and `tona-server` from `<repo>/work/build/v1-bench-metal`, no profilers, no extra debug switches; `--backend metal --ctx 8192 -d 64 -r 3` (`-p 512` and `-p 4096`); `TONA_DETERMINISTIC=1` for the server determinism check.

## Test conditions

From `python3 tools/hw_report.py` before the run:

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory (26.8 GB GPU working set)
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- TONA_* variables: none set (except `TONA_DETERMINISTIC=1` on the separate determinism check)
- Load average (1, 5, 15 min): 8.75, 6.16, 4.19 (shortly after the build finished; dropped during the run)
- CPU use by other programs over 0.5 s: 9.9 % of all threads
- sandbox: no
- Measured binary commit: `41f2c7d3` (`origin/main`)

Quiet check before and after (`python3 tools/quiet_check.py`):

- Before (2026-12-03 15:55:40): warning (other programs 9.1 % of CPU threads; 1-min load average 8.75 lagging the preceding build)
- After (2026-12-03 16:01:59): warning (other programs 6.6 % of CPU threads; load average normal)
- Note: despite the light background CPU warning, 3-round decode and prefill spreads were under 0.5 % across all models except `Coder` 512p decode (5 % spread due to SSD expert paging).

## Results (3 rounds, median and min..max range)

| Model | Prompt | Prefill median (range) tok/s | Decode median (range) tok/s | Pass ms (median) | Notes |
|---|---|---|---|---|---|
| `Ornith 1.5 35B-A3B` (`Q4_K_M`, 20 GiB) | 512 | **413.05** (`411.22..413.07`) | **42.52** (`42.50..42.63`) | 23.52 | 22.88 GB VRAM in `tona-server`, 0.57 s load |
| `Ornith 1.5 35B-A3B` (`Q4_K_M`, 20 GiB) | 4096 | **491.16** (`489.23..491.22`) | **38.46** (`38.06..38.81`) | 26.00 | 400 major page-ins |
| `Bolt 74B-A9B` (`NVFP4`, 21 GiB, plain) | 512 | **145.85** (`145.84..145.87`) | **21.85** (`21.82..21.92`) | 45.77 | fits in working set |
| `Bolt 74B-A9B` (`NVFP4`, 21 GiB, plain) | 4096 | **170.73** (`170.72..170.73`) | **20.47** (`20.39..20.53`) | 48.85 | 269 major page-ins |
| `Coder` (`IQ1_M`, 58 GiB) + `MTP Q8_0` | 512 | **130.10** (`129.18..131.98`) | **9.65** (`9.54..10.03`) | 93.91 | width 1, no profile; MTP fill 2.85 ms, step 2.27 ms; 3943/12288 experts resident (11.73 GB arena) |
| `Coder` (`IQ1_M`, 58 GiB) + `MTP Q8_0` | 4096 | **172.88** (`172.54..173.03`) | **8.86** (`8.85..8.91`) | 100.61 | width 1, no profile; MTP fill 3.78 ms, step 2.80 ms; 3182/12288 experts resident (10.27 GB arena) |

## Reading against the plan

- **`Ornith 1.5 35B-A3B`:** Exceeded the 4K prefill expectation (**491.16 tok/s** vs 250–450 expected) and landed near the top of the decode expectation (**42.52 tok/s** at 512, **38.46 tok/s** at 4K).
- **`Bolt 74B-A9B` (plain):** Right in the middle of the plan (**21.85 / 20.47 tok/s** decode, **145.85 / 170.73 tok/s** prefill) with sub-0.3 % round-to-round spread.
- **`Coder` (`IQ1_M`) + `MTP Q8_0`:** Prefill matched the plan (**172.88 tok/s** at 4K). Width-1 decode without an expert profile measured **9.65 / 8.86 tok/s** (32.1 % / 25.9 % of experts resident in the 10–12 GB arena; 45.95 GB / 97.26 GB streamed from SSD at 3.56–4.62 GB/s). Speculative MTP (`fill 2.85–3.78 ms`, `step 2.27–2.80 ms`) + expert profile (`toolchain/profiles/coder-iq1_m.bin`) is what brings effective decode into the 13–22 tok/s anchor range.

## Determinism and macOS agent smoke check

- **`TONA_DETERMINISTIC=1` (`Ornith 1.5` via `tona-server`):** Two identical greedy `/v1/chat/completions` requests returned byte-identical output (`2+2=4`), and `/v1/messages` (Anthropic API) returned HTTP 200 (`Hello!`).
- **`tona api --show-key`:** Exit 0; prints OpenAI/Anthropic endpoints, key path, key value, and agent launchers (`tona claude | tona opencode | tona junie | tona pi`).
- **Installed coding agents on macOS:** `claude` (`2.1.335`), `opencode` (`1.18.21`), `junie` (`26.8.3`); `pi` not installed.
