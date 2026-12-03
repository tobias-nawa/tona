# Inkling-2-Mini (IQ3_S + DSpark) on Tona: Coding and Tool-Call Quality (2026-12-03, #49)

## Plan (written before the run)

**Question.** How well does Inkling-2-Mini (`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, ISTA-DASLab GSQ-RCO, with Apache-2.0 DSpark drafter `dspark-Inkling-2-Mini-Q8_0.gguf`) perform on Tona's own coding and tool-call suites compared apples-to-apples against our measured Coder (`Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M`, `research/measurements/2026-11-18-agent-eval-shard.md`) and Ornith (`Ornith-1.5-35B-Q4_K_M`, `research/measurements/2026-11-19-ornith-tona-rust-go.md`)?

**Decision.** Provide measured `"kind": "ours"` coding and tool-call numbers for `data/modeldb/models/inkling-2-mini.json` and `offer.json` so recommendations for Inkling-2-Mini are backed by our own measurements rather than vendor claims alone.
- Tool-call JSON gate: pass if >= 30/32 valid tool calls (Coder: 32/32).
- Per-language coding quality: record pass within 4 attempts (and first-try pass) on the exact same exercise prefixes and sampler settings as Coder and Ornith, and classify failures (compile/test failure, no parseable FILE block, token-limit truncation, loop/timeout, or infrastructure error).

**Size of the run (adjusted during the run).**
The initial plan targeted 224 tasks (32 JSON, 18 Python, 27 JS, 22 Rust, 25 TS, 100 C#), estimated at 1.5 to 2.0 h assuming ~45 s/exercise like Coder with thinking off. After the first 5 Python exercises took 28.8 min (~5.7 min/exercise) because Inkling-2-Mini's minimum effort level (`0`) still emits 2k to 16k reasoning tokens per attempt, the maintainer narrowed the scope to a symmetric cross-language slice:
- `json`: 32 tool-call prompts (`bench/agent/toolcall32.py`, greedy, `max_tokens: 200`).
- `python`: exact 18 exercises from the 72-exercise `SEED=139` prefix of the 144 valid Exercism exercises (100 % identical set to Coder in `2026-11-18-agent-eval-shard.md`).
- `javascript`: first 20 exercises from the same 72-exercise `SEED=139` prefix (18 completed before the scope switch, then exercises 19 and 20 re-run cleanly after removing the two interrupted records).
- `typescript`: first 10 of the 58 valid Exercism TypeScript exercises (`SEED=139` order, from `research/measurements/2026-11-19-polyglot-languages.md`).
- `rust`: exact 10 exercises from the 72-exercise `SEED=139` prefix (100 % identical set to Coder's Rust slice).
- `go`: first 10 exercises from the 72-exercise `SEED=139` prefix.
- `csharp`: first 10 of the 143 valid Exercism C# practice exercises (`SEED=139` order).
- Total: 32 tool-call prompts + 78 coding exercises across 6 languages.

**Settings (apples-to-apples with Coder and Ornith).**
- Engine: `tona-server` built from commit `1c51f20d` (contains Inkling HIP Turbo `#327` and DSpark `#330`), model `<repo>/work/models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, drafter `--dflash <repo>/work/models/draft/dspark-Inkling-2-Mini-Q8_0.gguf`, `--ctx 32768`.
- Sampling: `{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 1165}` for all polyglot exercises, 4 attempts in one conversation, `max_tokens: 16384`, thinking off (`--thinking` not given; renders `Thinking effort level: 0`, the minimum per model card). `toolcall32.py` uses greedy (`temperature: 0`, `max_tokens: 200`).
- Harness: `bench/polyglot` (rootless Podman, `--network=none`, 2 CPUs, 6 GB RAM, 240 s test timeout) and `bench/agent/toolcall32.py`.
- Benchmark data pins:
  - `Aider-AI/polyglot-benchmark` commit `7e0611e` (Python 34, Go 39, JavaScript 49, Rust 22 valid = 144 valid).
  - `exercism/csharp` commit `278333d` (143 valid, excluding `ledger`).
  - `exercism/typescript` commit `2de55fcd08eb` (58 valid, prepared by `research/measurements/2026-11-19-polyglot-languages.md`).

**Expectation (with tolerance, source).**
- Tool-call JSON: 30 to 32 / 32 (gate; Coder 32/32).
- Python (18): 10 to 15 / 18 (55 to 83 %; Coder IQ1_M solved 13/18 = 72 %).
- JavaScript (20): 10 to 16 / 20 (50 to 80 %; Coder IQ1_M solved 18/27 = 67 %).
- TypeScript (10): 5 to 8 / 10 (50 to 80 %).
- Rust (10): 2 to 6 / 10 (20 to 60 %; Coder IQ1_M solved 0/10; Ornith Q4_K_M solved 8/22 on llama.cpp).
- Go (10): 3 to 7 / 10 (30 to 70 %; Coder IQ1_M solved 1/17).
- C# (10): 5 to 9 / 10 (50 to 90 %; Coder IQ1_M 10-19 shard solved 82/100).
- Speed (by-product, not an `ab.py` timing measurement): decode 55 to 80 tok/s per request with DSpark.

**Active tooling.**
- `TONA_DIAG` unset, no profiler, no `TONA_DETERMINISTIC`, `ROCR_VISIBLE_DEVICES=0`, exclusive `scripts/gpu_queue.py --kind gpu` jobs.
- `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` ran immediately before and after every GPU block inside the queue slot.

## Test conditions

From `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` (before and after each GPU block; quality run, no timing claim):

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, `gfx1200`, 15.9 GiB VRAM (1.29 to 1.67 GiB held by others before/after runs)
- GPU (integrated): AMD Ryzen 9 9950X, `gfx1036`, 2.0 GiB VRAM (unused)
- RAM: 60.5 GiB (51.8 to 52.7 GiB available before runs)
- OS: Fedora Linux 44 (Workstation Edition), kernel `7.3.4-200.fc44.x86_64` (`x86_64`)
- Driver and toolkit: `hip 7.16.26385-0000000`
- `TONA_*` variables: `TONA_GPU_LOCK_HELD=1` (queue guard only)
- Commit: `1c51f20d`
- Server footprint (`tona-server` log): loaded in 0.4 to 1.9 s, `--ctx 32768` (KV int8 1.07 GB in VRAM), VRAM 13.35 GB, 0.0 GB pinned host memory.
- Quiet checks:
  - Block 1 (`json`, 08:31–08:32): before warning (1.29 GiB VRAM held by others); after warning (1.29 GiB VRAM held by others, 1 swap page/s).
  - Block 2 (`python` 18 + `javascript` 18, 08:32–11:59): before warning (1.29 GiB VRAM held by others, 8 swap pages/s); stopped cleanly at JS 18/27 to switch to the symmetric slice.
  - Block 3 (`rust` 10 + `typescript` 10 + `csharp` 10, 11:59–13:37): before warning (1.31 GiB VRAM held by others); after warning (1.59 GiB VRAM held by others).
  - Block 4 (`go` 10, 13:37–14:36): before warning (1.55 GiB VRAM held by others); after warning (1.56 GiB VRAM held by others).
  - Block 5 (`javascript` 19–20, 14:36–15:05): before warning (1.64 GiB VRAM held by others); after warning (1.52 GiB VRAM held by others).

## Results

Zero infrastructure errors across all 32 tool-call prompts and 78 coding exercises (191 coding attempts, 225 server requests total).

| Suite | Tasks | Pass (4 attempts) | Rate | First-try pass | Median req tok/s | Median tokens / exercise | Median wall / exercise | Truncated attempts (`length`) | No-FILE attempts |
|---|---|---|---|---|---|---|---|---|---|
| Tool-call JSON | 32 | **32/32** | **100.0 %** | 32/32 | 110.0 (decode) | 60 | 0.8 s | 0 | — |
| Python | 18 | **16/18** | **88.9 %** | 5/18 | 65.8 | 11,014 | 166 s | 3/47 | 3/47 |
| JavaScript | 20 | **13/20** | **65.0 %** | 3/20 | 59.4 | 26,560 | 496 s | 12/60 | 12/60 |
| TypeScript | 10 | **9/10** | **90.0 %** | 2/10 | 64.5 | 5,414 | 101 s | 3/24 | 3/24 |
| Rust | 10 | **9/10** | **90.0 %** | 4/10 | 65.1 | 6,214 | 93 s | 4/21 | 4/21 |
| Go | 10 | **8/10** | **80.0 %** | 3/10 | 61.2 | 15,198 | 258 s | 5/25 | 6/25 |
| C# / .NET | 10 | **9/10** | **90.0 %** | 8/10 | 63.9 | 2,084 | 32 s | 3/14 | 3/14 |
| **Coding total** | **78** | **64/78** | **82.1 %** | **25/78** | **63.1** | — | — | **30/191** | **31/191** |

Server-log decode speed across all 225 requests (by-product, not an `ab.py` timing measurement): median **67.8 tok/s** (range 49.8 to 140.3 tok/s), median **2.67 tokens per pass** with DSpark (tool-call JSON: 92 to 140 tok/s, 4.0 to 7.2 tokens per pass).

Failed exercises (14 of 78):
- Python (2): `python/dot-dsl`, `python/forth`
- JavaScript (7): `javascript/forth`, `javascript/transpose`, `javascript/go-counting`, `javascript/meetup`, `javascript/food-chain`, `javascript/rest-api`, `javascript/ocr-numbers` (note: first 10 JavaScript exercises passed 9/10)
- TypeScript (1): `typescript/all-your-base`
- Rust (1): `rust/fizzy`
- Go (2): `go/robot-simulator`, `go/kindergarten-garden`
- C# (1): `csharp/rational-numbers`

## Reading against the plan

- **Tool-call JSON (32/32):** inside expectation (30 to 32); gate passed.
- **Python (16/18 = 88.9 %):** above expectation (10 to 15) and above Coder's 13/18 (72.2 %) on the identical 18 exercises.
- **JavaScript (13/20 = 65.0 %):** inside expectation (10 to 16) and in line with Coder's 18/27 (66.7 %).
- **TypeScript (9/10 = 90.0 %), Rust (9/10 = 90.0 %), Go (8/10 = 80.0 %):** all **above expectation**. Rust 9/10 contrasts sharply with Coder's 0/10 on the exact same 10 exercises and Ornith's 8/22 (36.4 %) on llama.cpp.
- **C# (9/10 = 90.0 %, 8/10 first-try):** at the top of expectation (5 to 9) and in line with Coder's 82/100 (82.0 %).
- **Decode speed (67.8 tok/s median):** inside expectation (55 to 80 tok/s).
- **Behavioral finding (native reasoning latency):** Even at Tona's `--thinking off` (`Thinking effort level: 0`, the model's minimum), Inkling-2-Mini emits substantial reasoning blocks (typically 2k to 16k tokens per attempt). **30 of the 31 no-FILE attempts** were caused by `finish_reason=length` hitting the `16,384` token cap inside a reasoning loop (notably `javascript/ocr-numbers`, which hit 16,384 tokens on all 4 attempts). This confirms the model card's warning and establishes a clear practical trade-off for recommendations: Inkling-2-Mini delivers very high multi-language coding accuracy (82.1 % across 6 languages, including 9/10 Rust and 8/10 Go) at ~68 tok/s decode, but spends more wall-clock time per turn than non-reasoning models unless output/turn budgets are bounded.
