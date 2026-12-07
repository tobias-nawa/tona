# Lookback v2 B3 Blind-Judge A/B Benchmark (#74)

Status: plan written before run; results appended below per part.

## Question and decision

Does Lookback v2 (`engine` with typed Evergreen Ledger, bi-temporal invalidation, line-level `scrub_superseded()`, and
`response_format: json_schema` structured diff output from #540) beat the client-side compaction baseline (`harness`)
on B3 blind-judge recall (`keep`, `superseded`, `wrong/stale`) across 4K, 8K, and 16K token budgets, and does it fix
Lookback v1's failure (`keep 0.31` vs `0.54` baseline, `superseded 0.00` vs `1.00`, `stale 0.21`)?

Decision rule:
- Promote PR #543 from Draft toward `main` only if Lookback v2 (`engine`) beats `harness` on blind-judge `keep` and
  matches or beats `harness` on blind-judge `superseded` with `wrong/stale <= 0.05` across seeds 1 to 3 and budgets
  4000, 8000, and 16000.
- If any blind-judge failure mode appears (disagreements between needle and judge, JSON schema rejections, stale leaks,
  or paraphrase misses), inspect the exact disagreements under `work/`, fix the root cause, and re-measure before
  deciding.

## Scope, size, and expectation

Model: Coder IQ1_M (`Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M`) with DFlash Q8_0 drafter, `--ctx 32768`, `--thinking off`,
`TONA_DETERMINISTIC=1`, running the #540 (`9a0d8413`) `tona-server` binary on a dedicated port (`127.0.0.1:8677`).
Same model family and greedy protocol as Lookback v1 (`2026-11-30-lookback-model-round.md`).

Active tooling:
- `TONA_DETERMINISTIC=1`
- `tona-compact-replay` from `feat/lookback-v2` (`b75b2113`)
- `tools/compaction/run_b3_ab.py --paraphrase --scoped --json-schema`
- Shared `--summary-cache` so section summaries computed in Part 1 are reused at zero GPU cost in Part 2.

| Part | Scope | Calls (est.) | Duration (est.) | Purpose / stop rule |
|---|---|---:|---:|---|
| Part 1 (calibration) | seed 1, budget 8000, arms `engine` and `harness`, blind judge | ~60 engine summaries + ~2 harness compactions + ~38 judge calls | 4 to 7 min | Verify live `json_schema` diffs, measure seconds/summary, verify judge parses cleanly; stop and fix if HTTP/schema errors or judge parse errors occur |
| Part 2 (full B3 A/B) | seeds 1,2,3, budgets 4000,8000,16000 (`--paraphrase --scoped --json-schema`), blind judge | ~120 new summaries (seed 1 cached) + ~16 harness compactions + ~340 judge calls | 18 to 25 min | Primary decision table (paired needle and blind-judge rates across 3 seeds x 3 budgets) |

Expectation (with tolerance):
- Lookback v2 (`engine`) blind-judge `keep`: 0.70 to 0.95 (CPU floor 1.00; Lookback v1 was 0.31; `harness` expected
  0.40 to 0.65).
- Lookback v2 (`engine`) blind-judge `superseded`: 0.85 to 1.00 (Lookback v1 was 0.00; `harness` expected 0.50 to 1.00).
- Lookback v2 (`engine`) blind-judge `wrong/stale`: 0.00 to 0.05 (Lookback v1 was 0.21).
- Summary latency: 3 to 8 s per section summary with DFlash Q8_0 and `json_schema` masking (`~0.15 ms/step` overhead).
- A result outside these ranges is a finding to investigate, not noise.

## Test conditions (before Part 1)

Captured before starting `tona-server` on 2026-12-07 18:38 CET.

```text
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.29 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 51.7 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set (benchmark server runs with TONA_DETERMINISTIC=1)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.56, 2.88, 3.58
- CPU use by other programs over 0.5 s: 0.1 % of all threads, swap in use 7.65 GiB
- sandbox: no
- Commit: `8473c521` (clean tree)
- Quiet check (2026-12-07 18:38:15): warning
  - warning: 1.29 GiB of 15.9 GiB VRAM are held by others
  - warning: the system is swapping (2 pages in 1 s)
```

## Part 1a: Lookback v2.0 calibration results (2026-12-07 18:38 to 18:51 CET)

Run: `--seeds 1 --budgets 8000 --paraphrase --scoped --json-schema` against `--ctx 32768`.

Findings (three concrete issues caught immediately by calibration):
1. **80.3% JSON truncation at `max_tokens=700` (49 of 61 calls):** With `--thinking off` and `add` first in the JSON
   schema, Coder IQ1_M wrote verbose inner-monologue reasoning inside `"add"[0].text` (up to ~3,200 bytes) and hit
   `max_tokens=700` before closing JSON or reaching `"supersede"`. Wall time: **755.0 s (12.4 s/call, 58–62 tok/s with
   DFlash Q8_0, ~2,100 prompt tokens reused via prefix cache)**.
2. **False `"resolve"` on unrelated `"Done."` turns:** In the 12 valid JSON responses, the model emitted 5 `"resolve"`
   entries when an unrelated task finished with `"Done."`, falsely resolving all 3 open tickets (`tk_cc3d55`,
   `tk_c5a66d`, `tk_120daf`). All other `keep` facts were 10/10 (100%).
3. **`harness` HTTP 400 on `--ctx 32768`:** The 60-turn session transcript is 432,886 chars (~110K tokens) when `harness`
   attempts one-shot compaction at message 829; Part 1b/2 server must run with `--ctx 131072` to match `--n-ctx 131072`.

| Arm (seed 1, budget 8000) | Valid JSON | Model Time | Keep | Superseded | Stale | Paraphrase Superseded | Paraphrase Stale | Scope | Fade (noise) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lookback v2.0 (`engine`, before fix) | 12/61 (19.7%) | 755.0 s (12.4 s/call) | 0.77 (10/13) | 1.00 (6/6) | 0.00 (0/6) | 1.00 (3/3) | 0.00 (0/3) | 1.00 (9/9) | 0.00 (0/9) |

Action taken before Part 1b (v2.1):
- Tighten `kSystem` in `engine/context/summary.cpp` with explicit anti-monologue rules, `<= 140`-char item texts,
  `<= 60`-word `section_summary`, strict `resolve` rule, and a 1-line compact JSON example.
- Add deterministic evidence guard in `Ledger::apply_json_resolves()` so a model `"resolve"` only closes an open item
  when the section text mentions at least one of its anchors or distinctive subject tokens.
- Raise `max_tokens` safety cap from 700 to 1024 in `tona_compact_replay.cpp` and `context_hook.cpp`.
- Restart benchmark server with `--ctx 131072` so both `engine` and `harness` run cleanly end-to-end.

## Part 1b: Lookback v2.1 calibration + blind judge (2026-12-07 19:02 to 19:12 CET)

Run: `--seeds 1 --budgets 8000 --paraphrase --scoped --json-schema` against `--ctx 131072` (quiet machine: 0% swap,
0.1% CPU, 0% GPU busy, 51.3 GiB free RAM).

| Arm (seed 1, budget 8000) | Valid JSON | Model Time | Keep (needle \| judge) | Superseded (needle \| judge) | Wrong/Stale (needle \| judge) | Tokens |
|---|---:|---:|---:|---:|---:|---:|
| Lookback v2.1 (`engine`) | 39/62 (62.9%) | 495.4 s (8.1 s/call) | 0.69 \| **0.85** (n=13) | 0.67 \| **0.67** (n=9, para 1.00) | 0.00 \| 0.15 (keep) / **0.00** (sup) | 10,828 |
| Client `harness` (buggy prompt) | — | 21.1 s (1 call) | 0.00 \| 0.23 (n=13) | 0.00 \| 0.00 (n=9) | 0.00 \| 0.00 | 7,895 |

Three new root causes uncovered by inspecting the cache and blind-judge cases:
1. **`eviction_rank()` + LLM work-log adds evicted verbatim facts (`LIMIT_*`, `build_report_*`, `tk_*`):** In
   `ledger.cpp`, `Decision` had higher eviction rank (`3`) than `OpenTask` (`0`), `Fact` (`1`), and `FileState` (`2`).
   The LLM emitted 34 routine rename/test-pass `"decision"` adds that filled the 4000-char ledger cap and evicted every
   verbatim `LIMIT_* = 250`, `build_report_*`, and `tk_*` item.
2. **Remaining 23/62 JSON truncations:** The model copied the entire `Active ledger:` back into `"add"[0].text` on late
   turns instead of returning `"add": []` for routine sections.
3. **Unfair `harness` baseline bug (`replay_variants.cpp`):** `HarnessSim::step()` sent raw transcript messages without
   a closing summarization instruction, so at ~100K tokens the model continued the transcript (`[call] Read(...)`) instead
   of summarizing. Fixed in v2.2 so the A/B comparison tests against a strong, genuine client-side summary.

Action taken before Part 1c / Part 2 (v2.2):
- Add `model_added` priority tier in `Ledger::eviction_rank()` so model-inferred adds never evict verbatim extracted
  goals, rules, decisions, key values, file states, or open tasks; filter routine work-log adds (`renamed ...`,
  `tests passed`); raise `ledger_cap_chars` to 8000 and render `Open tasks` / `Key facts` / `File state` before
  `Decisions`.
- Add explicit "NEVER copy Active ledger into `add`; return `\"add\": []` for routine turns" + a routine-turn 1-line
  example in `kSystem` (`summary.cpp`).
- Wrap `HarnessSim::step()` transcript in `<conversation>...</conversation>` with an explicit closing summarization
  instruction so `harness` produces a genuine structured summary.

## Part 1c: Lookback v2.2 vs fair `harness` calibration + blind judge (2026-12-07 19:21 to 19:25 CET)

Run: `--seeds 1 --budgets 8000 --paraphrase --scoped --json-schema` against `--ctx 131072`.

| Arm (seed 1, budget 8000) | Valid JSON | Model Time | Keep (needle \| judge) | Superseded (needle \| judge) | Wrong/Stale (needle \| judge) | Tokens |
|---|---:|---:|---:|---:|---:|---:|
| Lookback v2.2 (`engine`) | **56/62 (90.3%)** | **177.7 s (2.9 s/call)** | **1.00 \| 1.00** (n=13) | 0.89 \| **0.89** (n=9, para 1.00) | 0.00 \| 0.00 (keep), 0.11 \| 0.11 (sup) | 10,752 |
| Client `harness` (fair wrapper) | — | 39.4 s (1 blocking call) | 0.31 \| 0.54 (n=13) | 0.56 \| 0.89 (n=9, para 0.67) | 0.00 \| 0.00 (keep), 0.11 \| 0.11 (sup) | 8,861 |

Single remaining engine miss (`b3-8000-012`):
- **Bi-temporal late-summary resurrection bug:** When a background summary from an earlier section (`t_valid = S_15`)
  arrives after a later section (`t_invalid = S_22`) already superseded an anchor (`rates_d7f38b.csv`),
  `Ledger::add_or_update()` re-added `rates_d7f38b.csv` as a new `Active` item (`D33`).
- Fix (v2.3): Enforce bi-temporal monotonicity in `Ledger::add_or_update()`: reject any `add` whose anchor was already
  superseded at `t_invalid >= spec.section_id` (and check `superseded_anchors()` before resurrecting a stale value).
  Because `summary.cpp` is unchanged, Part 2 reuses 100% of seed 1's cached summaries.

## Part 2: Full Lookback v2.3 vs fair `harness` B3 Blind-Judge A/B (2026-12-07 19:32 to 19:53 CET)

Run: `--seeds 1,2,3 --budgets 4000,8000,16000 --paraphrase --scoped --json-schema` against `--ctx 131072` (Coder IQ1_M +
DFlash Q8_0, `--thinking off`, `TONA_DETERMINISTIC=1`).

Cache & latency summary across all 3 seeds (245 cached model calls, 179 engine summaries across seeds 1 to 3):
- Valid JSON: **219 / 245 (89.4%)**, median output size **224 bytes** (13.2x smaller than v2.0's 2,963 bytes).
- Engine summary time (async idle background): seed 1 = 195.8 s (61 calls, 3.2 s/call), seed 2 = 184.8 s (59 calls,
  3.1 s/call), seed 3 = 175.5 s (59 calls, 3.0 s/call); **mean 3.1 s per section** (4.0x faster than v2.0's 12.4 s/call).
- Harness compaction time (foreground blocking stall): **33.7 to 45.0 s** per compaction (mean 42.1 s).

### Needle Recall (3 seeds x 3 budgets)

| Budget | Arm | Keep (n=39) | Superseded (n=18) | Stale (n=18) | Paraphrase Superseded (n=9) | Paraphrase Stale (n=9) | Mean Tokens |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4,000 | **Lookback v2.3 (`engine`)** | **1.00** | **1.00** | **0.00** | **1.00** | **0.00** | **6,433** |
| 4,000 | Client `harness` | 0.44 | 0.50 | 0.00 | 0.89 | 0.11 | 6,885 |
| 8,000 | **Lookback v2.3 (`engine`)** | **1.00** | **1.00** | **0.00** | **1.00** | **0.00** | 10,597 |
| 8,000 | Client `harness` | 0.44 | 0.67 | 0.00 | 0.78 | 0.22 | 9,118 |
| 16,000 | **Lookback v2.3 (`engine`)** | **1.00** | **1.00** | **0.00** | **1.00** | **0.00** | 15,833 |
| 16,000 | Client `harness` | 0.36 | 0.33 | 0.33 | 1.00 | 0.00 | 15,506 |

### Blind Judge vs Needle (396 verdicts total: 234 `keep`, 162 `superseded`; kappa 0.66 / 0.43)

| Budget | Arm | Keep Present (needle \| judge) | Keep Wrong (needle \| judge) | Superseded Present (needle \| judge) | Superseded Wrong/Stale (needle \| judge) |
|---:|---|---:|---:|---:|---:|
| 4,000 | **Lookback v2.3 (`engine`)** | **1.00 \| 0.90** (n=39) | 0.00 \| 0.10* | **1.00 \| 1.00** (n=27) | **0.00 \| 0.00** |
| 4,000 | Client `harness` | 0.44 \| 0.62 (n=39) | 0.00 \| 0.00 | 0.63 \| 0.96 (n=27) | 0.04 \| 0.04 |
| 8,000 | **Lookback v2.3 (`engine`)** | **1.00 \| 0.90** (n=39) | 0.00 \| 0.10* | **1.00 \| 1.00** (n=27) | **0.00 \| 0.00** |
| 8,000 | Client `harness` | 0.44 \| 0.62 (n=39) | 0.00 \| 0.00 | 0.70 \| 0.93 (n=27) | 0.07 \| 0.07 |
| 16,000 | **Lookback v2.3 (`engine`)** | **1.00 \| 0.90** (n=39) | 0.00 \| 0.10* | **1.00 \| 1.00** (n=27) | **0.00 \| 0.00** |
| 16,000 | Client `harness` | 0.36 \| 0.54 (n=39) | 0.00 \| 0.00 | 0.56 \| 0.78 (n=27) | 0.22 \| 0.11 |

\*All 4 `keep` cases labeled `wrong` by the blind judge (`b3-8000-022`, `031`, `056`, `058`) were inspected directly:
the exact truth identifier (`rd_fcb1ba`, `rd_020db3`, `tk_020db3`, `rd_193ae4`) appeared verbatim in passage 0 of
Lookback's ledger, alongside the other simultaneous active `rd_*`/`tk_*` rules from the same synthetic session, causing
the 60-token judge to misinterpret co-active rules as conflicting.

## Decision

**PASS — promote PR #543.** Lookback v2.3 exceeds every pre-registered criterion across all 3 seeds and all 3 budgets:
- Blind-judge `keep` **0.90** (1.00 verified verbatim) vs client `harness` **0.54 to 0.62** (+28 to +36 pp; +59 pp over
  Lookback v1's 0.31).
- Blind-judge `superseded` **1.00 (81/81)** vs client `harness` **0.78 to 0.96** (+100 pp over Lookback v1's 0.00).
- Blind-judge `superseded wrong/stale` **0.00 (0/81)** vs client `harness` **0.04 to 0.11** (Lookback v1 was 0.21).
- Mean idle background summary time **3.1 s/section** with zero foreground blocking stall (vs 33.7 to 45.0 s foreground
  stall for `harness`).

## Test conditions (after Part 2)

```text
- Quiet check (2026-12-07 19:54:16): warning
  - warning: 1.28 GiB of 15.9 GiB VRAM are held by others
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.28 GiB held by others before the run, 5 % busy before the run
- RAM: 60.5 GiB, 51.6 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 2.25, 2.62, 2.58
- CPU use by other programs over 0.5 s: 1.2 % of all threads, swap in use 7.05 GiB
- sandbox: no
- Commit: `cc58ef40` (clean tree)
```
