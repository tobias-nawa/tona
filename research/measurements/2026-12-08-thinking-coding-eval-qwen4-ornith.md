# Symmetric Thinking-Mode Coding and Tool-Call Evaluation: Qwen4-35B-A3B and Ornith 1.5 35B-A3B (2026-12-08)

## Plan (written before the runs)

**Question.** How do `Qwen4-35B-A3B` (`Q4_K_M` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`) and `Ornith 1.5 35B-A3B` (`Q4_K_M`, embedded MTP) perform on our exact 110-task coding and tool-call matrix when `--thinking on` is enabled, compared apples-to-apples against `Inkling 2 Mini` (which runs with native reasoning on at `64/78`) and against their own thinking-off baselines (`42/78` and `35/78`)?

**Decision.** Establish symmetric, apples-to-apples reasoning-on `"kind": "ours"` coding numbers for `Qwen4-35B-A3B` and `Ornith 1.5 35B-A3B` in `README.md`, `BENCHMARKS.md`, and `data/modeldb/models/`, alongside syncing the merged RTX 4060 Ti 8 GB results (`research/measurements/2026-12-07-cuda-final-sweep-rtx4060ti.md`). Previously, `Inkling 2 Mini` was evaluated with native reasoning enabled while `Qwen4-35B-A3B` and `Ornith 1.5` were evaluated with thinking off; measuring both with `--thinking on` removes that mode asymmetry.

**Scope and exercise selection (100% identical to `2026-12-03-coding-matrix-coder-ornith-inkling.md` and `2026-12-05-qwen4-35b-a3b-coding-eval.md`).**
- `json` (32): `bench/agent/toolcall32.py`, greedy (`temperature: 0`, `max_tokens: 200`).
- `python` (18): exact 18 Python exercises from the 72-exercise `SEED=139` prefix of the 144 valid Exercism exercises (`Aider-AI/polyglot-benchmark` commit `7e0611e`).
- `javascript` (20): first 20 JavaScript exercises from the same 72-exercise `SEED=139` prefix.
- `typescript` (10): first 10 valid Exercism TypeScript exercises (`SEED=139` order, 58 valid).
- `rust` (10): exact 10 Rust exercises from the 72-exercise `SEED=139` prefix.
- `go` (10): first 10 Go exercises from the 72-exercise `SEED=139` prefix.
- `csharp` (10): first 10 valid Exercism C# practice exercises (`SEED=139` order, 143 valid excluding `ledger`, offline NuGet cache mounted at `/nuget:ro`).
- Total: 32 tool-call prompts + 78 coding exercises = 110 tasks per model (220 evaluations across 2 models).

**Size of the run.**
- Expected duration: ~1.5 to 2.0 hours per model (~3.0 to 3.5 hours total for both models sequentially under `scripts/gpu_queue.py`) because thinking-on outputs 2k to 10k reasoning tokens per attempt at ~90 to 140 tok/s MTP decode.
- Size arithmetic: exact 78-exercise coding matrix matches `2026-12-03-coding-matrix-coder-ornith-inkling.md` and `2026-12-05-qwen4-35b-a3b-coding-eval.md` 1:1 so per-language and total deltas are paired across identical exercises (`n = 78`, SE ~4-5 pp overall).

**Settings (apples-to-apples).**
- Engine: `tona-server` (HIP Release, commit `748a798b`, RX 9060 XT `gfx1200`), `--ctx 65536 --thinking on --port 8091`.
  - Model 1: `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` + `--mtp mtp-Qwen4-35B-A3B-Q8_0.gguf`, `TONA_EXPERT_PROFILE=<repo>/toolchain/profiles/qwen4-35b-a3b.bin`.
  - Model 2: `Ornith-1.5-35B-Q4_K_M.gguf` (embedded MTP auto-enabled), `TONA_EXPERT_PROFILE=<repo>/toolchain/profiles/ornith-1.5-35b-a3b.bin`.
- Sampling (coding suites): `{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 1165}`, 4 attempts in one conversation, `max_tokens: 16384`.
- Pre-run sanity check per model: 1 coding prompt verifying `reasoning_chars > 0` (`reasoning_content` populated) and valid `FILE:` blocks in `content`.
- Harness: `bench/polyglot` (rootless Podman, `--network=none`, 2 CPUs, 6 GB RAM, 240 s test timeout) and `bench/agent/toolcall32.py`.

**Expectation (with tolerance, source).**
- `Qwen4-35B-A3B` (`--thinking on`): coding total 56 to 70 / 78 (72% to 90%, up from 42/78 thinking off), with largest gains in Python (7/18 -> 13-17/18), JavaScript (7/20 -> 13-17/20), and Go (5/10 -> 7-9/10); strong first-try pass rate (up from 7/78); median decode 85 to 115 tok/s with MTP.
- `Ornith 1.5 35B-A3B` (`--thinking on`): coding total 50 to 66 / 78 (64% to 85%, up from 35/78 thinking off), with strong gains in Python (5/18 -> 11-16/18), JavaScript (8/20 -> 12-16/20), and Go (2/10 -> 6-8/10); median decode 115 to 150 tok/s with embedded MTP.
- Tool-call JSON (`toolcall32.py`, `max_tokens: 200`): watch closely for truncation under `--thinking on` (if thinking consumes >160 tokens before tool-call emission, `toolcall32.py` at `max_tokens: 200` may score lower than thinking-off 32/32; record raw exact score and any truncation causes without altering the harness).

**Active tooling.**
- `TONA_DIAG` unset, `TONA_MEGA_PROF` unset, `TONA_DETERMINISTIC` unset, `ROCR_VISIBLE_DEVICES=0`, exclusive `scripts/gpu_queue.py --kind gpu`.
- `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` recorded before and after each model block.

## Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, `gfx1200`, 15.9 GiB VRAM, `0%` busy before each block (integrated `gfx1036`, 2.0 GiB VRAM unused)
- RAM: 60.5 GiB (`51.8 GiB` available before Block 1; `51.6 GiB` available before Block 2)
- OS: Fedora Linux 44 (Workstation Edition), kernel `7.3.4-200.fc44.x86_64` (`x86_64`)
- Driver and toolkit: `rocm 10.1.0`
- cgroup limits of this shell: none set; sandbox: no
- Commit: `748a798b` (`tona-server` HIP Release build)
- `TONA_*` variables: `TONA_GPU_ARCH=gfx1200`, `TONA_GPU_LOCK_HELD=1`, `TONA_EXPERT_PROFILE=<repo>/toolchain/profiles/<model>.bin` (`TONA_DIAG`, `TONA_MEGA_PROF`, `TONA_DETERMINISTIC` unset)
- Block 1 (`Qwen4-35B-A3B` `--thinking on`, 03:44 to 08:34):
  - Server footprint: loaded in `7.9 s`, `ctx 65536` (`KV int8 0.75 GB in RAM`), VRAM `10.78 GB`, `101` expert slots per layer, `18.1 GB` pinned host memory, `256` MTP experts converted to `Q2_0` on GPU (`226 MB` in `0.3 s`), warm-up `0.49 s`.
  - Load average before: `1.61, 2.5, 2.89`; CPU use by other programs over 0.5 s: `0.1%` of all threads.
  - Quiet check before (`2026-12-08 03:44:18`): warning (`2.06 GiB` of `15.9 GiB` VRAM held by others).
  - Quiet check after (`2026-12-08 08:34:23`): warning (`2.02 GiB` of `15.9 GiB` VRAM held by others).
  - Pre-run sanity check: `finish=stop`, `completion_tokens=57`, `reasoning_chars=88`, `content_chars=117`, parsed `add.py`.
- Block 2 (`Ornith 1.5 35B-A3B` `--thinking on`, 08:34 to 12:44):
  - Server footprint: loaded in `8.4 s`, `ctx 65536` (`KV int8 0.75 GB in VRAM`), VRAM `10.00 GB`, `96` expert slots per layer, `19.5 GB` pinned host memory, embedded MTP layer in VRAM, warm-up `0.44 s`.
  - Load average before: `1.38, 1.98, 1.9`; CPU use by other programs over 0.5 s: `3.1%` of all threads.
  - Quiet check before (`2026-12-08 08:34:41`): warning (`2.04 GiB` of `15.9 GiB` VRAM held by others; `14` swap pages in 1 s).
  - Quiet check after (`2026-12-08 12:44:23`): warning (`1.36 GiB` of `15.9 GiB` VRAM held by others).
  - Pre-run sanity check: `finish=stop`, `completion_tokens=50`, `reasoning_chars=92`, `content_chars=75`, parsed `add.py`.

## Results: symmetric 7 x 6 matrix

Pass within 4 attempts (tool-call JSON: single greedy call). Baselines come from `research/measurements/2026-12-03-coding-matrix-coder-ornith-inkling.md` (`Inkling 2 Mini`, `Coder`, `Ornith 1.5` thinking off) and `research/measurements/2026-12-05-qwen4-35b-a3b-coding-eval.md` (`Qwen4-35B-A3B` thinking off).

| Suite | Tasks | Inkling 2 Mini (reasoning on) | Qwen4-35B-A3B (thinking on) | Ornith 1.5 (thinking on) | Coder (thinking off) | Qwen4-35B-A3B (thinking off) | Ornith 1.5 (thinking off) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tool-call JSON | 32 | 32/32 (100.0%) | 32/32 (100.0%) | 32/32 (100.0%) | 32/32 (100.0%) | 32/32 (100.0%) | 32/32 (100.0%) |
| Python | 18 | 16/18 (88.9%) | 12/18 (66.7%) | 12/18 (66.7%) | 13/18 (72.2%) | 7/18 (38.9%) | 5/18 (27.8%) |
| JavaScript | 20 | 13/20 (65.0%) | 15/20 (75.0%) | 13/20 (65.0%) | 12/20 (60.0%) | 7/20 (35.0%) | 8/20 (40.0%) |
| TypeScript | 10 | 9/10 (90.0%) | 8/10 (80.0%) | 8/10 (80.0%) | 7/10 (70.0%) | 8/10 (80.0%) | 7/10 (70.0%) |
| Rust | 10 | 9/10 (90.0%) | 8/10 (80.0%) | 8/10 (80.0%) | 0/10 (0.0%) | 6/10 (60.0%) | 5/10 (50.0%) |
| Go | 10 | 8/10 (80.0%) | 6/10 (60.0%) | 7/10 (70.0%) | 5/10 (50.0%) | 5/10 (50.0%) | 2/10 (20.0%) |
| C# / .NET | 10 | 9/10 (90.0%) | 10/10 (100.0%) | 10/10 (100.0%) | 10/10 (100.0%) | 9/10 (90.0%) | 8/10 (80.0%) |
| Coding total | 78 | 64/78 (82.1%) | 59/78 (75.6%) | 58/78 (74.4%) | 47/78 (60.3%) | 42/78 (53.8%) | 35/78 (44.9%) |

### First-try pass rate, reasoning overhead, and observed decode speed (by-product, not `ab.py`)

| Metric | Inkling 2 Mini (reasoning on) | Qwen4-35B-A3B (thinking on) | Ornith 1.5 (thinking on) | Qwen4-35B-A3B (thinking off) | Ornith 1.5 (thinking off) |
|---|---:|---:|---:|---:|---:|
| Coding pass@4 | 64/78 (82.1%) | 59/78 (75.6%) | 58/78 (74.4%) | 42/78 (53.8%) | 35/78 (44.9%) |
| Coding pass@1 | 25/78 (32.1%) | 18/78 (23.1%) | 32/78 (41.0%) | 7/78 (9.0%) | 16/78 (20.5%) |
| Coding attempts | 191 | 197 | 182 | 247 | 241 |
| Truncated (`length` at 16K) | 30/191 (15.7%) | 18/197 (9.1%) | 11/182 (6.0%) | 0/247 (0.0%) | 1/241 (0.4%) |
| No-file (`finish=stop` / total) | - | 1 / 12 | 5 / 6 | 1 / 1 | - |
| Coding completion tokens | - | 1,533,996 | 1,517,877 | - | - |
| Thought tokens (share of coding output) | - | 1,225,027 (79.9%) | 1,348,557 (88.8%) | 0 (0.0%) | 0 (0.0%) |
| Median thought tokens per coding attempt | - | 4,585 (3 to 14,363) | 6,917 (20 to 14,366) | 0 | 0 |
| Tool-call thought tokens (budget 150) | - | 14 median (0 to 37) | 23 median (15 to 54) | 0 | 0 |
| Server-log median decode (coding reqs) | 67.8 tok/s (all) | 90.5 tok/s (81.2 to 172.8, `n=197`) | 110.8 tok/s (85.5 to 205.2, `n=182`) | 107.6 tok/s (all) | 147.2 tok/s (all) |
| Server-log median decode (all 110-task reqs) | 67.8 tok/s | 92.1 tok/s (`n=229`) | 113.6 tok/s (`n=214`) | 107.6 tok/s (`n=279`) | 147.2 tok/s (`n=273`) |
| Median tokens per pass (coding reqs) | 2.67 (all) | 2.38 (2.06 to 6.34) | 2.84 (2.35 to 6.83) | 3.20 (all) | 4.00 (all) |
| Coding wall time | - | 17,047.8 s (4.74 h) | 14,619.9 s (4.06 h) | 3,868.4 s (1.07 h) | - |

### Per-suite breakdown: `Qwen4-35B-A3B` (`--thinking on`)

| Suite | Pass@4 | Pass@1 | Attempts | Truncated | No-file | Completion tokens | Wall time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tool-call JSON | 32/32 (100.0%) | 32/32 | 32 | 0 | - | - | ~15 s |
| Python | 12/18 (66.7%) | 4/18 | 47 | 4 | 2 | 369,524 | 4,150.6 s |
| JavaScript | 15/20 (75.0%) | 3/20 | 56 | 6 | 5 | 508,811 | 5,679.1 s |
| TypeScript | 8/10 (80.0%) | 3/10 | 24 | 0 | 0 | 190,224 | 2,146.5 s |
| Rust | 8/10 (80.0%) | 2/10 | 27 | 5 | 4 | 197,085 | 2,194.8 s |
| Go | 6/10 (60.0%) | 1/10 | 28 | 2 | 1 | 205,887 | 2,182.9 s |
| C# / .NET | 10/10 (100.0%) | 5/10 | 15 | 1 | 0 | 62,465 | 693.9 s |
| Coding total | 59/78 (75.6%) | 18/78 | 197 | 18 | 12 | 1,533,996 | 17,047.8 s |

Eleven of the 12 no-file attempts on `Qwen4-35B-A3B` occurred on `finish=length` truncations (only 1 non-truncated attempt omitted a `FILE:` block).

### Per-suite breakdown: `Ornith 1.5 35B-A3B` (`--thinking on`)

| Suite | Pass@4 | Pass@1 | Attempts | Truncated | No-file | Completion tokens | Wall time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tool-call JSON | 32/32 (100.0%) | 32/32 | 32 | 0 | - | - | ~12 s |
| Python | 12/18 (66.7%) | 7/18 | 47 | 0 | 2 | 418,418 | 3,879.6 s |
| JavaScript | 13/20 (65.0%) | 4/20 | 54 | 4 | 0 | 504,645 | 5,111.6 s |
| TypeScript | 8/10 (80.0%) | 5/10 | 21 | 0 | 3 | 114,168 | 1,118.7 s |
| Rust | 8/10 (80.0%) | 4/10 | 21 | 3 | 0 | 182,923 | 1,786.8 s |
| Go | 7/10 (70.0%) | 3/10 | 26 | 4 | 1 | 249,206 | 2,294.0 s |
| C# / .NET | 10/10 (100.0%) | 9/10 | 13 | 0 | 0 | 48,517 | 429.2 s |
| Coding total | 58/78 (74.4%) | 32/78 | 182 | 11 | 6 | 1,517,877 | 14,619.9 s |

Only 1 of the 6 no-file attempts on `Ornith 1.5` came from a `finish=length` truncation; the other 5 finished cleanly without `FILE:` headers.

## Reading against the plan

- **Coding total (`Qwen4-35B-A3B` `--thinking on`):** `59/78` (`75.6%`, `+17` exercises / `+21.8 pp` over thinking off) landed squarely inside the `56` to `70/78` expectation. JavaScript (`15/20`, up from `7/20`) outperformed `Inkling 2 Mini` (`13/20`), C# reached `10/10`, and Rust rose to `8/10`. Python (`12/18`, `+5`) and Go (`6/10`, `+1`) rose substantially, one exercise below the lower edge of the pre-run per-suite guesses (`13` and `7`).
- **Coding total (`Ornith 1.5 35B-A3B` `--thinking on`):** `58/78` (`74.4%`, `+23` exercises / `+29.5 pp` over thinking off) landed in the middle of the `50` to `66/78` expectation, matching `Qwen4` within 1 exercise. Standout gains occurred in Python (`5/18` to `12/18`), Go (`2/10` to `7/10`), Rust (`5/10` to `8/10`), and C# (`8/10` to `10/10`, `9/10` on attempt 1). Its first-try pass rate doubled from `16/78` (`20.5%`) to `32/78` (`41.0%`), ahead of `Inkling 2 Mini` (`25/78`, `32.1%`).
- **Tool-call JSON (`toolcall32.py`, `max_tokens: 200`):** Both models scored `32/32` (`100.0%`) with `--thinking on`, beating the risk flagged in the plan. Tona's thinking budget cap (`150` tokens at `max_tokens: 200`) kept thought chains compact (`14` median tokens on `Qwen4`, `23` median on `Ornith 1.5`), leaving headroom for valid tool calls on every prompt.
- **Speed and duration vs expectation:** Total wall time (`8.80 h` across both models vs `3.0` to `3.5 h` estimated) was longer than planned because both models spent `79.9%` (`Qwen4`) to `88.8%` (`Ornith 1.5`) of their `1.52M` to `1.53M` coding tokens inside reasoning chains (median `4,585` and `6,917` thought tokens per attempt). Observed decode rates (`90.5 tok/s` coding / `92.1 tok/s` overall on `Qwen4`; `110.8 tok/s` coding / `113.6 tok/s` overall on `Ornith 1.5`) sat inside expectation on `Qwen4` and slightly below the `115` to `150 tok/s` guess on `Ornith 1.5` because free-form reasoning accepts fewer speculative draft tokens per pass (`2.38` and `2.84 tok/pass`) than direct code emission (`3.20` and `4.00 tok/pass`). Both still decoded faster than `Inkling 2 Mini` (`67.8 tok/s`) and truncated less often (`9.1%` and `6.0%` vs `15.7%`).
- **Product takeaway:** `Inkling 2 Mini` (`64/78`, `82.1%`, 11.9 GB) remains #1 overall on the 6-language coding matrix, especially on Python (`16/18`), while `--thinking on` lifts `Qwen4-35B-A3B` (`59/78`, `75.6%`) and `Ornith 1.5` (`58/78`, `74.4%`) well ahead of `Coder` (`47/78`, `60.3%`) and into the same band as `Inkling 2 Mini`, at the cost of roughly `4x` more tokens per coding task than thinking-off direct answers.
