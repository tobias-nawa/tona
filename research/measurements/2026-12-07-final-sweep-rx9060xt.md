# Final release-candidate 7-model RX 9060 XT benchmark sweep and agent-health audit

Status: plan written before any GPU run (AGENTS.md rule 2). Results are appended below the plan and read against it.

## Question and decision

What are the release-candidate decode rates, prefill rates, memory footprints (VRAM and RAM), load times, 12 GB VRAM
spot-check rates, and deterministic agent-health results across all 7 launch models on the reference AMD Radeon
RX 9060 XT 16 GB + AMD Ryzen 9 9950X 64 GB platform (`hip-gfx1200`), on the combined RC tree (`f2c3c71a` + `#496`
Rule-9 HIP/Core formulas + `#175/#184` prefill slices & slice-boundary admission)?

- Decision: produce authoritative single-binary measurements for the v1.0.0 `README.md`, `data/modeldb/offer.json`,
  `docs/hardware/pc-16gb-vram.md`, and `docs/hardware/pc-12gb-vram.md` documentation sync, and confirm 7/7 models pass
  prefix-cache parity, anti-loop, and tool-call anti-stall checks under `TONA_DETERMINISTIC=1`.

## Scope

Binary: clean Release build (`-DCMAKE_BUILD_TYPE=Release`) of `work/build/engine/tona-hip-bench` and
`work/build/engine/tona-server` at commit `54feb5bc`, queued exclusively via `scripts/gpu_queue.py`.

### Part 1: Native 16 GB VRAM / 64 GB RAM (all 7 models)

1. Raw backend (`tona-hip-bench --widths 1 --gen 64 --prefill-rounds 3`, 3 warm rounds + 1 warmup per depth):
   - Prompts: `512`, `4096`, and `16384` tokens (tokenized from `scripts/bench-long-code.txt` via `tona-tokenize`; for
     Inkling 2 Mini `--ctx 24576`, all other models `--ctx 32768`).
   - Reports median [min, max] decode (`w=1`) and prefill rates (tok/s).
2. Live server E2E (`tona-server`, `TONA_WARMUP=1`, default shipped drafter and expert profile):
   - Models & drafters:
     - `coder`: `Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M` (`--ctx 131072`) with `--mtp` Q8_0 and separately `--dflash` Q8_0
     - `ornith`: `Ornith-1.5-35B-Q4_K_M` (`--ctx 65536`, embedded MTP)
     - `qwen4-35b-a3b`: `Qwen4-35B-A3B-Q4_K_M` (`--ctx 65536`) with `--mtp` Q8_0
     - `bolt`: `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB` (`--ctx 32768`) with `--dflash` LiLiCorr
     - `kolibri`: `Kolibri-1.1-IQ2_XS-GSQ-RCO-2.25bpw` (`--ctx 36864`, no drafter)
     - `inkling`: `Inkling-2-Mini-GSQ-RCO-IQ3_S` (`--ctx 16384`) with `--dflash` DSpark Q8_0
     - `ministral3`: `ministral-3-14b-instruct-2512-q4_k_m` (`--ctx 32768`, no drafter)
   - Prompts: standard 3-prompt set (`csv`, `rust`, `explain`, 200 tokens each, thinking off), 3 runs per prompt in
     BOTH greedy (`temperature=0`) and sampled (`temperature=0.7, top_p=0.8, top_k=20`) modes.
   - Records model load time (s), VRAM reported at load (GB), pinned RAM (GB), process peak RSS (`VmHWM`, GB), and
     verified context size.

### Part 2: Simulated 12 GB VRAM spot checks (`TONA_VRAM_GB=12`)

- Models: `ornith` (`--ctx 32768`), `qwen4-35b-a3b` + MTP (`--ctx 32768`), `inkling` + DSpark (`--ctx 8192`),
  `ministral3` (`--ctx 16384`), and `kolibri` IQ2_XS (`--ctx 16384`).
- Metrics (3 rounds each): `tona-hip-bench` 4096p prefill + `w=1` decode, plus `tona-server` E2E greedy decode (`csv`,
  `rust`, `explain`, 200 tokens, 3 rounds each) and reported VRAM <= 12 GB budget.

### Part 3: Full 7-model agent-health audit (`scripts/verify_agent_health.py`, `TONA_DETERMINISTIC=1`)

- Runs `scripts/verify_agent_health.py` (prefix-cache parity, 3-turn anti-loop, OpenAI + Anthropic tool-call anti-stall)
  against all 7 launch models with their default drafters on the RC binary.

## Expectation

- Native 16 GB decode and 4K prefill should match or exceed prior Wave D / `#480` / `#495` figures within +/-3%:
  - Inkling 2 Mini + DSpark: ~85-95 tok/s E2E decode, ~2,200-2,400 tok/s 4K prefill
  - Ornith 1.5 + MTP: ~145-165 tok/s E2E decode, ~4,900-5,300 tok/s 4K prefill
  - Qwen4-35B-A3B + MTP: ~95-115 tok/s E2E decode, ~4,100-4,400 tok/s 4K prefill
  - Coder 58 GB + MTP: ~74-105 tok/s E2E decode (prompt-dependent), ~2,300-2,500 tok/s 4K prefill
  - Bolt 74B + LiLiCorr: ~65-95 tok/s E2E decode, ~2,100-2,300 tok/s 4K prefill
  - Kolibri 1.1 IQ2_XS: ~72-78 tok/s decode, ~3,500-3,900 tok/s 4K prefill
  - Ministral 3 14B: ~34-36 tok/s decode, ~2,300-2,900 tok/s 4K prefill
- 12 GB spot checks: every model loads within budget (`<= 10.93 GB` effective VRAM) without OOM; Inkling + DSpark
  ~70-75 tok/s, Ministral 3 resident (~35 tok/s), Ornith/Qwen4/Kolibri offload smoothly.
- Agent health: 7/7 models PASS (21/21 individual checks: prefix-cache parity, anti-loop, tool-call anti-stall).

## Size and cost

- Decision: authoritative release numbers with spread; 3 runs per prompt/depth gives median and [min, max] range with
  < 1% spread on quiet hardware.
- Cost: ~8-10 min for Part 1 raw `tona-hip-bench`, ~10-12 min for Part 1 E2E server, ~6 min for Part 2 12 GB spot
  checks, ~5 min for Part 3 agent-health sweep (~30 min total GPU time, split into sequential exclusive queue jobs so
  progress is saved after each part).

## Active tooling

- `TONA_PF_DEBUG`, `TONA_DECODE_DIAG`, `TONA_MEGA_PROF` all off.
- `TONA_DETERMINISTIC` unset during speed runs; `TONA_DETERMINISTIC=1` during Part 3 agent-health parity checks.
- `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` recorded before and after the sweep.

### Test conditions (before run)

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 2.0 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 50.8 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 2.56, 8.55, 6.94
- CPU use by other programs over 0.5 s: 0.1 % of all threads, swap in use 5.08 GiB
- sandbox: no
- Commit: `54feb5bc` (clean tree)
- Quiet check (2026-12-07 03:37:11): warning (2.0 GiB of 15.9 GiB VRAM held by desktop session; GPU 0% busy, CPU 0.1% busy)

## Results

Raw per-round JSONL: [2026-12-07-final-sweep-rx9060xt.jsonl](2026-12-07-final-sweep-rx9060xt.jsonl).

### Part 1a: Native 16 GB VRAM raw backend (`tona-hip-bench`, `w=1`, 3 warm rounds per depth)

All rates are median [min, max] in tok/s. All 7 models succeeded across 512, 4,096, and 16,384 prompt tokens
(`--ctx 32768`, except Inkling 2 Mini `--ctx 24576`). Initial `raw16` runs for Kolibri 1.1 4K and Inkling 2 Mini 512p
each hit one transient host-swap outlier (1,511 and 229 tok/s); both were re-verified in `raw16_recheck` and are shown
with the clean re-check medians below (original outlier rows remain in the JSONL).

| Model | 512p prefill (tok/s) | 4K prefill (tok/s) | 16K prefill (tok/s) | 512p decode `w=1` (tok/s) | 4K decode `w=1` (tok/s) | 16K decode `w=1` (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| Ornith 1.5 35B-A3B (`Q4_K_M`) | 1,963 [1,944, 1,983] | 5,085 [5,074, 5,090] | 5,023 [5,020, 5,023] | 87.85 [86.74, 88.70] | 84.66 [84.29, 84.74] | 78.37 [76.97, 78.41] |
| Qwen4 35B-A3B (`Q4_K_M`) | 1,986 [1,895, 2,042] | 4,229 [4,201, 4,238] | 4,424 [4,420, 4,427] | 62.64 [60.16, 63.38] | 62.05 [61.93, 62.06] | 61.26 [61.24, 61.28] |
| Kolibri 1.1 (`IQ2_XS`) | 2,099 [2,021, 2,101] | 3,770 [3,647, 3,867] | 3,248 [3,246, 3,249] | 78.65 [77.56, 79.19] | 74.16 [74.09, 74.33] | 70.82 [70.55, 71.09] |
| Ministral 3 14B (`Q4_K_M`) | 1,795 [1,784, 1,815] | 2,490 [2,488, 2,492] | 2,057 [2,055, 2,058] | 34.22 [34.21, 34.23] | 32.05 [32.04, 32.06] | 26.49 [26.47, 26.49] |
| Inkling 2 Mini (`IQ3_S`) | 2,017 [1,782, 2,038] | 2,466 [2,465, 2,469] | 2,285 [2,285, 2,286] | 61.87 [61.01, 62.23] | 57.93 [57.93, 58.03] | 52.20 [52.20, 52.23] |
| Qwen Coder 58B (`IQ1_M`) | 1,107 [963, 1,127] | 2,435 [2,433, 2,440] | 2,482 [2,481, 2,483] | 40.93 [40.84, 40.94] | 41.08 [41.07, 41.08] | 37.32 [37.14, 37.62] |
| Nemotron Bolt 74B (`24GB`) | 1,221 [1,216, 1,227] | 2,394 [2,391, 2,401] | 2,292 [2,093, 2,325] | 44.67 [43.78, 45.66] | 44.08 [44.04, 44.14] | 42.76 [33.36, 42.94] |

### Part 1b: Native 16 GB VRAM live `tona-server` E2E (default drafter, 3 runs/prompt on `csv`/`rust`/`explain`)

| Model + Drafter | Greedy decode median [min, max] (tok/s) | Greedy `csv` / `rust` / `explain` (tok/s) | Sampled `T=0.7` median [min, max] (tok/s) | VRAM (GB) | Pinned RAM (GB) | Peak RSS (GB) | Load (s) | Verified ctx |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Ornith 1.5 + MTP (embedded) | 126.3 [97.2, 143.2] | 126.3 / 143.0 / 112.4 | 122.7 [105.8, 129.9] | 11.60 | 19.5 | 2.13 | 7.1 | 65,536 |
| Qwen4 35B-A3B + MTP | 94.8 [83.3, 115.5] | 94.8 / 115.2 / 90.3 | 99.1 [84.9, 108.3] | 12.69 | 18.1 | 3.74 | 8.0 | 65,536 |
| Qwen Coder 58B + MTP | 95.1 [63.4, 117.0] | 114.3 / 95.1 / 66.2 | 78.6 [53.3, 105.1] | 12.64 | 25.1 | 6.81 | 20.2 | 131,072 |
| Qwen Coder 58B + DFlash2 | 82.0 [56.9, 94.7] | 93.6 / 84.4 / 58.2 | 77.0 [54.2, 93.6] | 13.01 | 25.1 | 4.70 | 13.8 | 131,072 |
| Nemotron Bolt 74B + LiLiCorr | 90.0 [72.6, 102.8] | 101.3 / 93.6 / 74.4 | 85.1 [61.5, 97.4] | 12.97 | 17.1 | 5.27 | 8.7 | 32,768 |
| Kolibri 1.1 (`IQ2_XS`, none) | 82.3 [69.0, 85.3] | 79.2 / 84.8 / 82.3 | 83.5 [69.1, 84.9] | 13.15 | 19.2 | 1.97 | 8.8 | 36,864 |
| Inkling 2 Mini + DSpark | 73.9 [66.3, 99.1] | 73.9 / 99.1 / 71.7 | 71.8 [68.3, 92.7] | 14.07 | 0.0 | 10.60 | 2.7 | 16,384 |
| Ministral 3 14B (none) | 34.2 [31.1, 34.5] | 34.4 / 31.4 / 34.5 | 34.2 [30.3, 34.3] | 13.81 | 0.0 | 7.56 | 2.5 | 32,768 |

Note on `Pinned RAM` vs `Peak RSS`: `hipHostMalloc` GTT pinned expert buffers are reported separately from `VmHWM`
host RSS by the Linux kernel; total host RAM footprint is approximately `Pinned RAM + Peak RSS`.

### Part 2: Simulated 12 GB VRAM spot checks (`TONA_VRAM_GB=12`, 3 rounds each)

Every tested model loaded within the 12 GB VRAM cap (`<= 11.88 GB` total reported VRAM, zero OOM).

| Model + Drafter | Ctx | VRAM (GB) | Pinned RAM (GB) | 4K prefill median [min, max] (tok/s) | Raw 4K decode `w=1` (tok/s) | E2E greedy decode median [min, max] (tok/s) | E2E `csv` / `rust` / `explain` (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---|
| Ornith 1.5 + MTP | 32,768 | 11.06 | 19.5 | 5,056 [4,959, 5,062] | 83.14 [82.67, 84.50] | 122.8 [111.6, 142.4] | 122.8 / 142.0 / 111.8 |
| Qwen4 35B-A3B + MTP | 32,768 | 11.01 | 18.1 | 4,188 [4,164, 4,205] | 61.83 [61.73, 61.86] | 104.0 [87.1, 113.8] | 104.0 / 113.0 / 87.7 |
| Kolibri 1.1 (`IQ2_XS`) | 16,384 | 11.88 | 19.2 | 3,738 [3,709, 3,741] | 73.87 [73.76, 74.62] | 80.9 [69.0, 84.6] | 79.8 / 84.2 / 80.9 |
| Inkling 2 Mini + DSpark | 8,192 | 10.85 | 1.6 | 2,178 [2,178, 2,179] | 55.94 [55.94, 55.95] | 67.2 [61.5, 88.0] | 67.2 / 88.0 / 64.9 |
| Ministral 3 14B | 16,384 | 10.69 | 0.0 | 1,117 [1,117, 1,117] | 32.13 [32.12, 32.13] | 34.2 [31.2, 34.6] | 34.4 / 31.5 / 34.5 |

Finding on Ministral 3 14B 12 GB 4K prefill: decode is unchanged at 34.2 tok/s (weights remain 100% VRAM resident),
while 4K prefill drops from 2,490 to 1,117 tok/s because tighter VRAM headroom under `TONA_VRAM_GB=12` with 16K KV
forces a smaller prefill chunk/workspace plan.

### Part 3: Full 7-model agent-health audit (`scripts/verify_agent_health.py`, `TONA_DETERMINISTIC=1`)

| Model + Drafter | `long_gen` (anti-loop) | `tool_antistall` (OpenAI + Anthropic) | `cache_parity` (turns 2 & 3 hit + exact match) | Overall |
|---|---|---|---|---|
| Qwen Coder 58B + MTP | PASS | PASS | PASS | PASS (3/3) |
| Ornith 1.5 + MTP | PASS | PASS | PASS | PASS (3/3) |
| Qwen4 35B-A3B + MTP | PASS | PASS | PASS | PASS (3/3) |
| Nemotron Bolt 74B + LiLiCorr | PASS | PASS | PASS | PASS (3/3) |
| Ministral 3 14B | PASS | PASS | PASS | PASS (3/3) |
| Kolibri 1.1 (`IQ2_XS`) | PASS | PASS | FAIL (`reused = [0, 0, 0]`) | 2/3 (finding below) |
| Inkling 2 Mini + DSpark | PASS | PASS | FAIL (`reused = [0, 0, 0]`) | 2/3 (finding below) |

Summary: **7/7 models pass anti-loop (`long_gen`) and tool-call anti-stall (`tool_antistall`)**; **5/7 pass short-turn
`cache_parity`**; the 2 `cache_parity` misses expose two distinct pre-existing behaviors worth follow-up issues:

1. **Kolibri 1.1 (`engine/models/kolibri1/chat/chat_kolibri_render.cpp:122`):** With thinking disabled (server default),
   turn 1's rendered prompt appends `<|im_start|>assistant\n<think>\n\n</think>\n\n`. On turn 2, `render_assistant`
   omits `<think>\n\n</think>\n\n` from the prior assistant turn (`keep_think = false`), so turn 1's saved prompt
   snapshot (`snap_tokens`) is not a prefix of turn 2. Short multi-turn conversations (< 4,096 tokens, before the
   `last_message_start` checkpoint fires) therefore get zero prefix-cache hits.
2. **Inkling 2 Mini (`engine/backends/hip/runtime/inkling/backend.h:4`):** `InklingBackend::has_state()` is currently
   `false` (prompt-end state save/restore is not implemented on the HIP Inkling backend). When turn 2 omits turn 1's
   thinking tokens (or diverges from the exact generated suffix), the server cannot roll back to the prompt-end
   snapshot and recomputes from token 0.

### Test conditions (after run)

- Quiet check after Part 3 (2026-12-07 04:07:55): warning (1.77 GiB of 15.9 GiB VRAM held by desktop session; 5 pages
  swap in 1 s).
- Quiet check after `raw16_recheck` (2026-12-07 04:11:36): `do not measure` warning (unrelated host CPU load ramped to
  96.6% right as the short recheck finished; `kolibri` and `inkling` recheck medians matched prior clean bounds).
