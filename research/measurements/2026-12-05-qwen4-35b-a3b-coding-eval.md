# Qwen4-35B-A3B (`Q4_K_M` + MTP) on Tona: Symmetric 110-Task Coding & Tool-Call Evaluation (2026-12-05)

## Plan (written before the runs)

**Question.** How does `Qwen/Qwen4-35B-A3B` (`Q4_K_M` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`, Apache-2.0) perform on Tona's exact 110-task symmetric coding and tool-call matrix compared apples-to-apples against our three previously measured 16 GB VRAM coding models (`Coder IQ1_M`, `Ornith 1.5 Q4_K_M`, and `Inkling-2-Mini IQ3_S`, from `research/measurements/2026-12-03-coding-matrix-coder-ornith-inkling.md`)?

**Decision.** Obtain complete, symmetric `"kind": "ours"` numbers across all 7 suites (`Tool-call JSON` + 6 programming languages) for `data/modeldb/models/qwen4-35b-a3b.json` and `BENCHMARKS.md` so every coding model recommendation in Tona rests on directly comparable measurements with zero missing cells.

**Scope and exercise selection (100 % identical to `2026-12-03-coding-matrix-coder-ornith-inkling.md`).**
- `json` (32): `bench/agent/toolcall32.py`, greedy (`temperature: 0`, `max_tokens: 200`).
- `python` (18): exact 18 Python exercises from the 72-exercise `SEED=139` prefix of the 144 valid Exercism exercises (`Aider-AI/polyglot-benchmark` commit `7e0611e`).
- `javascript` (20): first 20 JavaScript exercises from the same 72-exercise `SEED=139` prefix.
- `typescript` (10): first 10 valid Exercism TypeScript exercises (`SEED=139` order, 58 valid).
- `rust` (10): exact 10 Rust exercises from the 72-exercise `SEED=139` prefix.
- `go` (10): first 10 Go exercises from the 72-exercise `SEED=139` prefix.
- `csharp` (10): first 10 valid Exercism C# practice exercises (`SEED=139` order, 143 valid excluding `ledger`).
- Total: 32 tool-call prompts + 78 coding exercises = 110 tasks.

**Size of the run.**
- Expected duration: ~30 to 45 minutes total at ~85 to 105 tok/s MTP decode (non-reasoning / thinking-off mode, matching Coder and Ornith 1.5; ~20 to 35 s per exercise including Podman test execution).
- Decision threshold: Tool-call JSON >= 30/32 (gate); per-language scores compared directly against Coder (47/78 = 60.3 %), Ornith 1.5 (35/78 = 44.9 %), and Inkling-2-Mini (64/78 = 82.1 %).

**Settings (apples-to-apples).**
- Engine: `tona-server` (branch `feat/qwen4-35b-a3b`, RX 9060 XT `gfx1200`), `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` + `--mtp mtp-Qwen4-35B-A3B-Q8_0.gguf` + `TONA_EXPERT_PROFILE=<repo>/toolchain/profiles/qwen4-35b-a3b.bin`, `--ctx 65536`, `Qwen4Format` chat template (`Reasoning effort is set to off.` + compact `<think></think>`).
- Sampling: `{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 1165}`, 4 attempts in one conversation, `max_tokens: 16384`, thinking off (`--thinking` not passed, matching Coder and Ornith 1.5).
- Harness: `bench/polyglot` (rootless Podman, `--network=none`, 2 CPUs, 6 GB RAM, 240 s test timeout) and `bench/agent/toolcall32.py`.

**Expectation (with tolerance, source).**
- Tool-call JSON: 30 to 32 / 32 (gate).
- Coding total (thinking off): 45 to 68 / 78 (58 to 87 %); expected to outperform Ornith 1.5 (35/78) and solve Rust/Go cleanly without Coder's 0/10 Rust pruning drop.
- Speed (by-product, not `ab.py`): median decode 80 to 110 tok/s with MTP.

**Active tooling.**
- `TONA_DIAG` unset, `TONA_MEGA_PROF` unset, `TONA_DETERMINISTIC` unset, `ROCR_VISIBLE_DEVICES=0`.
- `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` before and after each block.

## Test conditions

From `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` (quality run, no `ab.py` timing claim):
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, `gfx1200`, 15.9 GiB VRAM, 1.94 to 1.97 GiB held by others before and after the run, 0 % busy before the run
- GPU (integrated): AMD 1002:13c0, `gfx1036`, 2.0 GiB VRAM, 0.02 GiB held by others, 0 % busy (unused)
- RAM: 60.5 GiB, 52.2 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel `7.3.4-200.fc44.x86_64` (`x86_64`)
- Driver and toolkit: `rocm 10.1.0`
- CPU use by other programs over 0.5 s: 0.1 % of all threads
- Server footprint (`--ctx 65536 --mtp`): loaded in 6.2 s, KV int8 0.75 GB in RAM, VRAM 12.58 GB, 126 expert slots per layer, 18.1 GB pinned host memory
- Quiet checks:
  - Block 1 (`json`, `python`, `javascript`, `typescript`, `rust`, `go`; 02:05–03:05): before warning (1.97 GiB VRAM held by others); after warning (1.95 GiB VRAM held by others).
  - Block 2 (`csharp` rerun after fixing offline NuGet cache mount; 03:11–03:16): before warning (1.94 GiB VRAM held by others); after warning (1.94 GiB VRAM held by others).

## Results: symmetric 7 x 4 matrix

Pass within 4 attempts (tool-call JSON: single greedy call). Prior 3 models from `research/measurements/2026-12-03-coding-matrix-coder-ornith-inkling.md`.

| Suite | Tasks | Qwen4-35B-A3B (`Q4_K_M` + MTP) | Coder (`IQ1_M` + MTP) | Ornith 1.5 (`Q4_K_M` + MTP) | Inkling-2-Mini (`IQ3_S` + DSpark) |
|---|---:|---:|---:|---:|---:|
| Tool-call JSON | 32 | **32/32** (100.0 %) | **32/32** (100.0 %) | **32/32** (100.0 %) | **32/32** (100.0 %) |
| Python | 18 | **7/18** (38.9 %) | **13/18** (72.2 %) | **5/18** (27.8 %) | **16/18** (88.9 %) |
| JavaScript | 20 | **7/20** (35.0 %) | **12/20** (60.0 %) | **8/20** (40.0 %) | **13/20** (65.0 %) |
| TypeScript | 10 | **8/10** (80.0 %) | **7/10** (70.0 %) | **7/10** (70.0 %) | **9/10** (90.0 %) |
| Rust | 10 | **6/10** (60.0 %) | **0/10** (0.0 %) | **5/10** (50.0 %) | **9/10** (90.0 %) |
| Go | 10 | **5/10** (50.0 %) | **5/10** (50.0 %) | **2/10** (20.0 %) | **8/10** (80.0 %) |
| C# / .NET | 10 | **9/10** (90.0 %) | **10/10** (100.0 %) | **8/10** (80.0 %) | **9/10** (90.0 %) |
| **Coding total** | **78** | **42/78 (53.8 %)** | **47/78 (60.3 %)** | **35/78 (44.9 %)** | **64/78 (82.1 %)** |

### First-try pass rate and observed speed (by-product, not `ab.py`)

| Metric | Qwen4-35B-A3B (`Q4_K_M` + MTP) | Coder (`IQ1_M` + MTP) | Ornith 1.5 (`Q4_K_M` + MTP) | Inkling-2-Mini (`IQ3_S` + DSpark) |
|---|---:|---:|---:|---:|
| Server-log median decode | **107.6 tok/s** (74.4–189.4, `n=279`) | **86.4 tok/s** (46.0–120.8) | **147.2 tok/s** (74.8–216.1) | **67.8 tok/s** (49.8–140.3) |
| Median tokens per pass | **3.20** (2.14–7.98) | **5.25** | **4.00** | **2.67** |
| First-try pass | **7/78** (Py 0/18, JS 0/20, TS 2/10, Rs 0/10, Go 0/10, C# 5/10) | TS 2/10, Go 0/10, C# 7/10, JS 2/20 | Py 1/18, JS 1/20, TS 4/10, Rs 3/10, Go 1/10, C# 6/10 | Py 5/18, JS 3/20, TS 2/10, Rs 4/10, Go 3/10, C# 8/10 |
| Truncated attempts (`length` at 16k) | **0 / 247** | 1 (Go) | 1 (Rust) | 30 / 191 (reasoning loops) |
| Model file footprint | 32.90 GB + 2.01 GB MTP (64 GB RAM + 16 GB VRAM) | 58.4 GB (64 GB RAM + 16 GB VRAM) | 21.7 GB (32 GB+ RAM + 16 GB VRAM) | 11.43 GB + 0.40 GB drafter (fits in 16 GB VRAM) |

### Per-suite breakdown (`Qwen4-35B-A3B`)

| Suite | Pass@4 | Pass@1 | Attempts | Truncated | No-file | Wall time |
|---|---:|---:|---:|---:|---:|---:|
| Tool-call JSON | 32/32 (100.0 %) | 32/32 | 32 | 0 | — | ~12 s |
| Python | 7/18 (38.9 %) | 0/18 | 63 | 0 | 0 | 599.0 s |
| JavaScript | 7/20 (35.0 %) | 0/20 | 74 | 0 | 0 | 1,675.3 s |
| TypeScript | 8/10 (80.0 %) | 2/10 | 26 | 0 | 0 | 224.6 s |
| Rust | 6/10 (60.0 %) | 0/10 | 31 | 0 | 0 | 243.1 s |
| Go | 5/10 (50.0 %) | 0/10 | 35 | 0 | 1 | 825.5 s |
| C# / .NET | 9/10 (90.0 %) | 5/10 | 18 | 0 | 0 | 300.9 s |
| **Coding total** | **42/78 (53.8 %)** | **7/78** | **247** | **0** | **1** | **3,868.4 s** |

### Diagnostic findings during the run

- **Chat template mismatch caught early (`Qwen3CoderFormat` -> `Qwen4Format`):** An initial run using `Qwen3CoderFormat` (`<think>\n\n</think>\n\n` without Qwen4's `Reasoning effort is set to off.` system preamble) failed 6 of the first 7 Python exercises and hit a 16,384-token repetition loop on `python/wordy`. Implementing the exact `Qwen4Format` template (verified byte-for-byte against the GGUF Jinja2 template) eliminated every truncation (`0/247` truncated attempts, `0` reasoning chars leaked, `246/247` attempts emitted valid `FILE:` blocks; the single non-file attempt was `go/robot-simulator` attempt 2 asking for `defs.go`).
- **C# offline NuGet cache mount caught by expectation check:** In Block 1, `csharp` returned `0/10` (all 40 attempts failed immediately with `statfs /var/tmp/claude/139/nuget: no such file or directory`). Restoring the 10 exercises' NuGet packages into `<repo>/work/tmp/poly-nuget` and re-running `csharp` cleanly yielded **9/10** (5/10 first-try; only `csharp/zebra-puzzle` failed). All other 6 suites had zero sandbox errors.
- **`javascript/zebra-puzzle`:** Hit the 240 s Podman timeout on attempts 1–3 with a brute-force permutation solver, then solved the puzzle cleanly on attempt 4 (998.1 s total wall time for that exercise).

## Reading against the plan

- **Tool-call JSON:** **32/32 (100.0 %)**, inside the 30 to 32/32 expectation and passing the gate cleanly.
- **Coding total (thinking off):** **42/78 (53.8 %)** — slightly below the 45 to 68/78 pre-run guess because thinking-off Python (7/18) and JavaScript (7/20) trail Coder (13/18, 12/20), while strongly typed languages are a standout strength: **TypeScript 8/10** (beating both Coder and Ornith 1.5), **Rust 6/10** (beating Ornith 1.5 5/10 and Coder 0/10), **Go 5/10** (tying Coder, +3 over Ornith 1.5), and **C# 9/10** (tying Inkling-2-Mini, +1 over Ornith 1.5). Overall **+7 exercises (+8.9 pp) ahead of Ornith 1.5** (35/78) with a clean Apache-2.0 license and **107.6 tok/s** median MTP decode speed (24.5 % faster than Coder's 86.4 tok/s).
