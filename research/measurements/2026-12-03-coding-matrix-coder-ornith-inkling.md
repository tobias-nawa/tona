# Three-Model Coding and Tool-Call Matrix on Tona: Coder vs Ornith 1.5 vs Inkling-2-Mini (2026-12-03, #49, #165)

## Plan (written before the runs)

**Question.** How do Tona's three main coding models on the 16 GB VRAM RX 9060 XT profile compare apples-to-apples across the exact same 7 suites (Tool-call JSON + 6 programming languages) under identical prompts, sandboxes, and sampler settings?

**Models compared (all on `tona-server` HIP backend, `gfx1200`):**
1. **Coder**: `Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M` (pinned shard 2026-10-19) + `--mtp mtp-Qwen3.8-Flash-Next-Q8_0.gguf` + `--profile experts-coder-1019.bin`, `--ctx 65536`.
2. **Ornith 1.5**: `Ornith-1.5-35B-Q4_K_M.gguf` (built-in MTP head), `--ctx 65536`.
3. **Inkling-2-Mini**: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` + `--dflash dspark-Inkling-2-Mini-Q8_0.gguf`, `--ctx 32768`.

**Decision.** Establish a symmetric, zero-missing-cell 7×3 benchmark matrix backed exclusively by our own measurements (`"kind": "ours"` in `data/modeldb/models/`) so hardware and language recommendations reflect directly comparable numbers.

**Scope and exercise selection (100 % identical across all 3 models).**
- `json` (32): `bench/agent/toolcall32.py`, greedy (`temperature: 0`, `max_tokens: 200`).
- `python` (18): exact 18 Python exercises from the 72-exercise `SEED=139` prefix of the 144 valid Exercism exercises (`Aider-AI/polyglot-benchmark` commit `7e0611e`).
- `javascript` (20): first 20 JavaScript exercises from the same 72-exercise `SEED=139` prefix.
- `typescript` (10): first 10 valid Exercism TypeScript exercises (`SEED=139` order, `exercism/typescript` commit `2de55fcd08eb`, 58 valid from `research/measurements/2026-11-19-polyglot-languages.md`).
- `rust` (10): exact 10 Rust exercises from the 72-exercise `SEED=139` prefix.
- `go` (10): first 10 Go exercises from the 72-exercise `SEED=139` prefix.
- `csharp` (10): first 10 valid Exercism C# practice exercises (`SEED=139` order, `exercism/csharp` commit `278333d`, 143 valid excluding `ledger`).
- Total: 32 tool-call prompts + 78 coding exercises = 110 tasks per model.

**Settings.**
- Sampling for all coding suites: `{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 1165}`, 4 attempts in one conversation, `max_tokens: 16384`, `--thinking` not passed (server default off: Qwen3/Ornith `<think>\n\n</think>`, Inkling `Thinking effort level: 0` — note that effort `0` is Inkling's minimum and still emits native reasoning blocks; see `research/measurements/2026-12-03-inkling-coding-eval.md`).
- Harness: `bench/polyglot` (rootless Podman, `--network=none`, 2 CPUs, 6 GB RAM, 240 s test timeout) and `bench/agent/toolcall32.py`.
- Data provenance:
  - Inkling-2-Mini (all 7 suites): measured 2026-12-03 (`research/measurements/2026-12-03-inkling-coding-eval.md`, commit `1c51f20d`).
  - Coder: `json` (32/32), `python` (13/18), `rust` (0/10) from the identical exercise lists in `research/measurements/2026-11-18-agent-eval-shard.md`; `javascript` (20), `typescript` (10), `go` (10), `csharp` (10) measured fresh on 2026-12-03 (commits `1c51f20d` / `9e2c8903`, same `tona-server` build).
  - Ornith 1.5 (all 7 suites): measured fresh on 2026-12-03 (commit `9e2c8903`, same `tona-server` build).

**Expectation (with tolerance, source).**
- Tool-call JSON: all 3 models >= 30/32 (gate).
- Coder: strong on C# (8 to 10/10), Python (13/18 known), JS (10 to 15/20), TS (6 to 9/10); weak on Rust (0/10 known) and Go (1 to 5/10).
- Ornith 1.5: fastest decode (100 to 150 tok/s); stronger than Coder on Rust (3 to 7/10); moderate on other languages with thinking off.
- Inkling-2-Mini: already measured at 64/78 (82.1 %) overall, ~68 tok/s decode.

**Active tooling.**
- `TONA_DIAG` unset, no profiler, no `TONA_DETERMINISTIC`, `ROCR_VISIBLE_DEVICES=0`, exclusive `scripts/gpu_queue.py --kind gpu` jobs.
- `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` ran before and after each GPU block.

## Test conditions

All new runs on 2026-12-03 (quality runs, no `ab.py` timing claim):
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, `gfx1200`, 15.9 GiB VRAM (1.28 to 1.67 GiB held by others)
- RAM: 60.5 GiB
- OS: Fedora Linux 44 (Workstation Edition), kernel `7.3.4-200.fc44.x86_64` (`x86_64`)
- Driver and toolkit: `hip 7.16.26385-0000000`
- `TONA_*` variables: `TONA_GPU_LOCK_HELD=1`
- Quiet checks:
  - Coder (`typescript` 10, `go` 10, `csharp` 10; 15:05–15:35): before warning (1.53 GiB VRAM held by others, 52.0 GiB RAM available); after warning (1.59 GiB VRAM held by others).
  - Coder (`javascript` 20; 15:37–16:06, resumed at #10 after server restart): before block 1 warning (1.38 GiB VRAM held by others, 52.6 GiB RAM available); before block 2 `do not measure` (parallel host builds used 94.7 % CPU threads, 11.5 GiB RAM free — quality run, pass/fail unaffected); after warning (1.28 GiB VRAM held by others, 21 swap pages/s).
  - Ornith 1.5 (all 7 suites; 16:06–16:46): before warning (1.28 GiB VRAM held by others, 53.5 GiB RAM available, 27 swap pages/s); after warning (1.28 GiB VRAM held by others).
  - Inkling-2-Mini (all 7 suites): see `research/measurements/2026-12-03-inkling-coding-eval.md`.

## Results: symmetric 7 × 3 matrix

Pass within 4 attempts (tool-call JSON: single greedy call).

| Suite | Tasks | Coder (`IQ1_M` + MTP) | Ornith 1.5 (`Q4_K_M` + MTP) | Inkling-2-Mini (`IQ3_S` + DSpark) |
|---|---:|---:|---:|---:|
| Tool-call JSON | 32 | **32/32** (100.0 %) | **32/32** (100.0 %) | **32/32** (100.0 %) |
| Python | 18 | **13/18** (72.2 %) | **5/18** (27.8 %) | **16/18** (88.9 %) |
| JavaScript | 20 | **12/20** (60.0 %) | **8/20** (40.0 %) | **13/20** (65.0 %) |
| TypeScript | 10 | **7/10** (70.0 %) | **7/10** (70.0 %) | **9/10** (90.0 %) |
| Rust | 10 | **0/10** (0.0 %) | **5/10** (50.0 %) | **9/10** (90.0 %) |
| Go | 10 | **5/10** (50.0 %) | **2/10** (20.0 %) | **8/10** (80.0 %) |
| C# / .NET | 10 | **10/10** (100.0 %) | **8/10** (80.0 %) | **9/10** (90.0 %) |
| **Coding total** | **78** | **47/78 (60.3 %)** | **35/78 (44.9 %)** | **64/78 (82.1 %)** |

### First-try pass rate and observed speed (by-product, not `ab.py`)

| Metric | Coder (`IQ1_M` + MTP) | Ornith 1.5 (`Q4_K_M` + MTP) | Inkling-2-Mini (`IQ3_S` + DSpark) |
|---|---:|---:|---:|
| Server-log median decode | **86.4 tok/s** (46.0–120.8) | **147.2 tok/s** (74.8–216.1) | **67.8 tok/s** (49.8–140.3) |
| Median tokens per pass | **5.25** | **4.00** | **2.67** |
| First-try pass (new 2026-12-03 runs) | TS 2/10, Go 0/10, C# 7/10, JS 2/20 | Py 1/18, JS 1/20, TS 4/10, Rs 3/10, Go 1/10, C# 6/10 | Py 5/18, JS 3/20, TS 2/10, Rs 4/10, Go 3/10, C# 8/10 |
| Truncated attempts (`length` at 16k) | 1 (Go) | 1 (Rust) | 30 / 191 (reasoning loops) |
| Model file footprint | 58.4 GB (64 GB RAM + 16 GB VRAM) | 21.7 GB (32 GB+ RAM + 16 GB VRAM) | 11.43 GB + 0.40 GB drafter (fits in 16 GB VRAM, 0 GB pinned RAM) |

### Failure notes

- **Ornith `go/poker`**: Ornith's generated Go code sliced a multi-byte UTF-8 card suit by byte index, producing invalid UTF-8 bytes in `go test` output (`UnicodeDecodeError` in the harness stdout decoder). Counted as a model failure (the test itself failed on `invalid card value`). Zero other exceptions across all runs.
- **Coder `go` (5/10 vs 1/17 in 2026-11-18)**: Coder solved 5/10 on this 10-exercise Go prefix (with 0/10 first-try and 4-attempt recovery), higher than its 1/17 on the earlier build; the 10-exercise sample has a wide Wilson interval (24 to 76 %) and 0/10 first-try shows Go still requires multiple retries.
- **Ornith thinking-off sensitivity**: Ornith 1.5 is a reasoning model whose chat template skips thinking when `--thinking` is off (`<think>\n\n</think>`). With thinking off it runs very fast (147.2 tok/s median decode, 39 min for all 110 tasks) and stays strong on C# (8/10), TypeScript (7/10), and Rust (5/10), but drops on Python (5/18), JavaScript (8/20), and Go (2/10).
- **Inkling-2-Mini native reasoning**: Even at effort `0` (`--thinking off`), Inkling-2-Mini emits 2k to 16k reasoning tokens per turn, which drives its high coding pass rate (64/78 = 82.1 %, winning 5 of 6 languages) at the cost of higher wall-clock time per exercise.

## Reading against the plan and summary trade-offs

- **Tool-call JSON**: All three models pass the gate at **32/32 (100.0 %)**.
- **Inkling-2-Mini (`IQ3_S` + DSpark)** leads overall coding quality (**64/78 = 82.1 %**), winning Python (16/18), JavaScript (13/20), TypeScript (9/10), Rust (9/10), and Go (8/10), while fitting completely inside 16 GB VRAM (13.35 GB at 32K context). Trade-off: longer per-turn latency due to native reasoning tokens.
- **Coder (`IQ1_M` + MTP)** is the strongest concise non-reasoning coder (**47/78 = 60.3 %** at **86.4 tok/s** decode), leading C# (10/10; 82/100 in the full run) and matching strong Python/JS/TS performance with fast turnaround. Trade-off: 0/10 Rust and ~58 GB RAM footprint.
- **Ornith 1.5 (`Q4_K_M` + MTP)** is the fastest model (**147.2 tok/s** median decode, 21.7 GB footprint) and strongly beats Coder on Rust (**5/10** vs **0/10**) while matching TypeScript (7/10) and scoring 8/10 on C#. Trade-off: lower thinking-off accuracy on Python (5/18), JS (8/20), and Go (2/10).
