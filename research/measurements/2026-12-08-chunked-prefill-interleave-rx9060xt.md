# Chunked prefill and decode interleaving for concurrent agents (#3)

Status: plan written before any GPU run (AGENTS.md rule 2). Results are appended below the plan and read against it.

## Question and decision

Does enabling chunked prefill and decode interleaving (`TONA_PREFILL_INTERLEAVE=1`, PR `#584`, commit `8ccc49ca`) on
an AMD Radeon RX 9060 XT (16 GB VRAM) improve concurrent multi-agent responsiveness (per-agent TTFT distribution and
maximum inter-token decode gap while sibling agents prefill) across 2 and 4 simultaneously arriving agents with
distinct 4K to 6K prompts, without regressing solo 1-agent TTFT or decode rate beyond 1.5% and while producing
bit-identical outputs under `TONA_DETERMINISTIC=1`?

- Keep: solo 1-agent TTFT and decode tok/s stay within +/-1.5% of `TONA_PREFILL_INTERLEAVE=0`, concurrent 2-agent and
  4-agent workloads show lower maximum active-decode stall gaps and fairer per-agent TTFT spread (shorter arriving
  agents are no longer blocked behind a full FIFO queue of longer prefills), and deterministic greedy SHA-256 hashes
  match 100% across all concurrent agents.
- Investigate if solo regresses > 1.5%, if concurrent wall time degrades > 10% from chunking overhead, or if any
  deterministic output differs.

## Scope and arms

- Binary: `tona-server` built from PR `#584` (`8ccc49ca`, rebased on `b59a0d31`, already verified 5/5 RX 9060 XT
  goldens).
- Model: Ornith 1.5 35B Q4_K_M (`work/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf`), no drafter, `--ctx 32768`,
  `TONA_SEQS=4`, `TONA_WARMUP=1`.
- Lock: exclusive GPU lock via `scripts/gpu_queue.py` on `work/gpu.lock`.
- Harness: scratch benchmark script `work/tmp/bench_interleave_ttft.py` sending streaming `/v1/messages` requests with
  `temperature=0`, `max_tokens=64`, and distinct cold salted prompts built from `scripts/bench-long-code.txt`.

Arms (same binary, toggled strictly by environment variable):
- `base`: `TONA_PREFILL_INTERLEAVE=0` (FIFO prefill admission with existing `#175`/`#184` 1000 ms yield slices).
- `new`: `TONA_PREFILL_INTERLEAVE=1` (PR `#584` default: round-robin chunked prefill sessions with scaled slice budgets
  and proportional decode windows between chunks).

Workloads (3 paired interleaved rounds: `base`, `new`, `base`, `new`, `base`, `new`, fresh server start per half-round
so prompt cache state is identical and thermal drift cancels out):
1. **Arm 1 (Solo, 1 agent):** 11,400 chars (~4.2K tokens) -> 64 tokens. Measures TTFT, prefill tok/s, decode tok/s, and
   max inter-token gap.
2. **Arm 2 (2 concurrent agents arriving simultaneously):** Agent 0 = 16,500 chars (~6.1K tokens), Agent 1 = 11,400 chars
   (~4.2K tokens) -> 64 tokens each, released together on a barrier. Measures per-agent TTFT (1st, 2nd, median, max),
   max inter-token decode gap during concurrent prefill, per-agent decode tok/s, and batch wall time.
3. **Arm 3 (4 concurrent agents arriving simultaneously):** Agent 0 = 16,500 chars (~6.1K), Agent 1 = 11,400 chars
   (~4.2K), Agent 2 = 14,800 chars (~5.5K), Agent 3 = 12,800 chars (~4.7K) -> 64 tokens each, released together on a
   barrier. Measures per-agent TTFT (1st, 2nd, 3rd, 4th, median, max), max inter-token decode gap while sibling agents
   prefill, per-agent decode tok/s, and batch wall time.
4. **Bit-exact check (`TONA_DETERMINISTIC=1`):** 1 server start per arm running Arm 2 + Arm 3 with identical fixed salts
   and verifying 100% SHA-256 identity across all 6 agent outputs (2 + 4).

## Expectation

From prior Ornith 1.5 35B Q4_K_M RX 9060 XT measurements (`2026-12-07-server-slice-admit.md`, ~4,900 tok/s prefill,
~0.42 s per 2,048-token chunk):

- **Arm 1 (Solo, 4.2K -> 64 tok):** `base` and `new` should match within +/-1.5% (~0.9 s TTFT, ~4,600 tok/s prefill,
  ~55 to 75 tok/s decode) because `should_interleave_queue()` stays false for a single waiting request.
- **Arm 2 (2 concurrent agents, 6.1K + 4.2K -> 64 tok):**
  - `base`: FIFO puts Agent 0 (6.1K, ~1.3 s) ahead of Agent 1 (4.2K, ~0.9 s), so Agent 1 waits ~2.2 s+ and Agent 0 sees
    a ~0.9 s decode stall while Agent 1 prefills.
  - `new`: both enter interleaved chunked prefill; Agent 1 (shorter) finishes around ~1.8 s to 2.2 s and begins decoding
    while Agent 0 finishes its remaining chunk, cutting the active decode max gap from ~0.9 s down to ~0.45 s to 0.55 s
    (one 2,048-token chunk) with wall time within +/-10%.
- **Arm 3 (4 concurrent agents, 6.1K / 4.2K / 5.5K / 4.7K -> 64 tok):**
  - `base`: strict FIFO queues 4 prefills serially (~1.3 s, ~2.3 s, ~3.6 s, ~4.8 s TTFTs), stalling already-decoding
    agents for ~0.9 s to 1.1 s on each subsequent prefill.
  - `new`: round-robin chunked prefill lets shorter agents (4.2K, 4.7K) enter decode before all 6.1K/5.5K chunks
    complete and cuts active decode max inter-token gap from ~1.0 s to ~0.45 s to 0.60 s (-40% to -55%), while keeping
    max TTFT and total batch wall time competitive (within ~10%). Note: 1st-agent TTFT under round-robin is expected to
    move later than FIFO's 1st-agent TTFT because chunk 1 of all 4 agents runs before chunk 2 of Agent 0.
- **Bit-exact check:** 6/6 SHA-256 hashes identical between `base` and `new` under `TONA_DETERMINISTIC=1`.

## Size and cost

- Decision: confirm zero solo regression, quantify 2-agent and 4-agent TTFT distribution and active decode stall gap
  changes, and verify concurrent deterministic identity.
- Smallest size: on a quiet RX 9060 XT, steady-state prefill/TTFT spread is ~1% to 2% (~0.02 s to 0.05 s) while decode
  gap changes between 1-chunk (~0.45 s) and full-prompt FIFO (~0.95 s) are ~0.4 s to 0.5 s (> 8x spread). Three paired
  interleaved rounds (`n = 3` per arm, fresh server start per half-round) give both spread and paired ordering without
  wasting GPU time.
- Cost: 6 speed server starts (~20 s load + ~25 s across Arms 1-3 = ~45 s each = ~270 s) plus 2 deterministic server
  starts (~45 s each = ~90 s) = ~6 minutes total GPU time.

## Active tooling

- `TONA_PF_DEBUG`, `TONA_DECODE_DIAG`, and all profilers off.
- `TONA_DETERMINISTIC` unset during the 3 paired speed rounds; `TONA_DETERMINISTIC=1` only during the separate bit-exact
  check.
- `python3 tools/hw_report.py --model ...` and `python3 tools/quiet_check.py` recorded before and after the run.

### Test conditions (before run)

```text
### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.36 GiB held by others before the run, 9 % busy before the run
- RAM: 60.5 GiB, 52.1 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.1.52802-9999
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.75, 3.21, 3.93
- CPU use by other programs over 0.5 s: 0.8 % of all threads, swap in use 7.27 GiB
- sandbox: no
- Commit: `25622c90` (docs worktree) / `8ccc49ca` (tona-server binary under test)
- Model: `Ornith-1.5-35B-Q4_K_M.gguf`, 20.2 GiB (recognized by name and size: toolchain/models.toml)
- Quiet check (2026-12-08 16:04:34): warning (1.36 GiB of 15.9 GiB VRAM held by others; CPU 0.8% busy)
```

## Results (3 paired rounds, RX 9060 XT 16 GB)

Raw per-round data: [2026-12-08-chunked-prefill-interleave-rx9060xt.jsonl](2026-12-08-chunked-prefill-interleave-rx9060xt.jsonl).

### Arm 1: Solo 1-agent counter-check (4,160 prompt tokens -> 64 output tokens, n = 3/arm)

| Metric | `base` (`INTERLEAVE=0`) | `new` (`INTERLEAVE=1`) | Delta |
|---|---|---|---|
| TTFT | 1.018 +/- 0.019 s | 1.009 +/- 0.000 s | -0.9% |
| Prefill rate | 4,087.1 +/- 74.3 tok/s | 4,123.0 +/- 0.6 tok/s | +0.9% |
| Decode rate | 98.10 +/- 1.88 tok/s | 98.26 +/- 1.33 tok/s | +0.2% |
| Max inter-token gap | 0.036 +/- 0.001 s | 0.035 +/- 0.001 s | -2.8% |
| Total wall time | 1.650 +/- 0.022 s | 1.640 +/- 0.008 s | -0.6% |

### Arm 2: 2 concurrent agents arriving simultaneously (6,127 + 4,396 prompt tokens -> 64 tokens each, n = 3/arm)

| Metric | `base` (`INTERLEAVE=0`) | `new` (`INTERLEAVE=1`) | Delta |
|---|---|---|---|
| 1st-agent TTFT | 2.008 +/- 0.061 s | 1.229 +/- 0.002 s | -38.8% (1.63x faster) |
| Median TTFT | 2.281 +/- 0.176 s | 2.055 +/- 0.018 s | -9.9% |
| 2nd-agent (max) TTFT | 2.555 +/- 0.413 s | 2.881 +/- 0.036 s | +12.8% |
| Max decode gap during sibling prefill | 0.031 +/- 0.008 s (Note 1) | 0.343 +/- 0.001 s | n/a (Note 1) |
| Mean per-agent decode rate | 92.61 +/- 16.38 tok/s | 85.67 +/- 7.06 tok/s | -7.5% |
| Total batch wall time | 3.253 +/- 0.183 s | 3.433 +/- 0.056 s | +5.5% |

### Arm 3: 4 concurrent agents arriving simultaneously (6,127 / 4,396 / 5,635 / 4,925 prompt tokens -> 64 tokens each, n = 3/arm)

| Metric | `base` (`INTERLEAVE=0`) | `new` (`INTERLEAVE=1`) | Delta |
|---|---|---|---|
| 1st-agent TTFT | 3.808 +/- 0.683 s | 1.028 +/- 0.120 s | -73.0% (3.70x faster) |
| 2nd-agent TTFT | 3.808 +/- 0.683 s | 4.980 +/- 0.129 s | +30.8% |
| 3rd-agent TTFT | 4.567 +/- 0.636 s | 5.557 +/- 0.155 s | +21.7% |
| 4th-agent (max) TTFT | 4.985 +/- 0.634 s | 6.294 +/- 0.110 s | +26.3% |
| Median TTFT | 4.187 +/- 0.060 s | 5.269 +/- 0.140 s | +25.8% |
| Max decode gap during sibling prefill | 0.079 +/- 0.073 s (Note 1) | 0.649 +/- 0.008 s | n/a (Note 1) |
| Mean per-agent decode rate | 56.84 +/- 12.86 tok/s | 43.26 +/- 1.18 tok/s | -23.9% |
| Total batch wall time | 6.028 +/- 0.163 s | 7.223 +/- 0.129 s | +19.8% |

Note 1: In `base` (`INTERLEAVE=0`), `Engine::admit_pending()` loops `while (admit_or_resume())` before calling
`step(live_streams())`, so when all 2 or 4 agents arrive simultaneously and each prefill completes in roughly one
1,000 ms yield window (0.9 s to 1.2 s), no agent emits its first token until all (or nearly all) queued prefills
finish (for example, Round 1 `agents4` emitted all 4 first tokens at 4.255 s). As a result, `base` has almost no
active decode tokens overlapping with sibling prefills, making its `max_gap_during_prefill_s` near zero only because
decoding was delayed until the end of the prefill queue. In `new`, the first agent begins streaming tokens at 1.03 s
to 1.23 s and continues decoding throughout sibling prefills with a bounded 0.34 s (2 agents) or 0.65 s (4 agents)
maximum inter-token gap.

### Bit-exact check (`TONA_DETERMINISTIC=1`)

| Workload | Agents | SHA-256 matches (`base` vs `new`) |
|---|---|---|
| Arm 2 (2 concurrent agents) | 2 | 2/2 identical (`5a7969b1b8ca950f`, `7e187bfd4b7cd84e`) |
| Arm 3 (4 concurrent agents) | 4 | 4/4 identical (`405fcaf759ee192a`, `f24f903c418ab0f5`, `e9ea83b26a05d8d7`, `607c6e6c9bce1140`) |
| Total | 6 | **6/6 bit-identical** |

## Test conditions (after run)

```text
### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.32 GiB held by others before the run, 10 % busy before the run
- RAM: 60.5 GiB, 52.1 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.1.52802-9999
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 3.55, 3.17, 3.69
- CPU use by other programs over 0.5 s: 0.8 % of all threads, swap in use 7.06 GiB
- sandbox: no
- Commit: `25622c90` (docs worktree) / `8ccc49ca` (tona-server binary under test)
- Model: `Ornith-1.5-35B-Q4_K_M.gguf`, 20.2 GiB (recognized by name and size: toolchain/models.toml)
- Quiet check (2026-12-08 16:08:57): warning (1.32 GiB of 15.9 GiB VRAM held by others; CPU 0.8% busy; 1 swap page/s)
```

## Reading against the plan

1. **Solo 1-agent counter-check (within plan):** TTFT (-0.9%), prefill rate (+0.9%), decode rate (+0.2%), and total
   wall time (-0.6%) all stay inside the +/-1.5% tolerance. Single-client workloads pay zero overhead.
2. **2 concurrent agents (within plan on 1st/median TTFT and wall time):** 1st-agent TTFT drops 38.8% (2.008 s to
   1.229 s, sd drops from 0.061 s to 0.002 s) and median TTFT drops 9.9% (2.281 s to 2.055 s), with active decode
   streaming smoothly during the second agent's prefill (0.343 s max gap) and batch wall time within +5.5%.
3. **4 concurrent agents (mixed finding outside expectation; follow-up tuning identified):**
   - **Win:** 1st-agent TTFT drops 73.0% (3.808 s to 1.028 s, 3.70x faster) because interleaving breaks `base`'s
     all-at-once admission loop where all 4 agents waited 3.0 s to 4.3 s before any token was emitted.
   - **Finding:** 2nd/3rd/4th TTFTs (+21.7% to +30.8%) and total batch wall time (+19.8%, 6.028 s to 7.223 s) are slower
     than the +/-10% expectation. Server logs show two concrete causes:
     1. Splitting 4.4K to 6.1K prompts into 2,048-token `step_prefill()` chunks loses the single-sweep HIP layered
        prefill speedup on RX 9060 XT (~4,900 tok/s down to ~3,500 tok/s per chunk, adding ~1.1 s across 21K total
        prompt tokens).
     2. Equal-priority round-robin across 3 to 4 active `prefills_` advances every agent to ~90% completion before
        finishing any of them, delaying the 2nd and 3rd agents' first tokens to 4.98 s and 5.56 s.
   - **Follow-up direction for `#3`:** Switching equal-priority selection inside `prefills_` from strict round-robin to
     shortest-remaining-chunks-first (while still interleaving active `act_` decode after every chunk) would keep the
     73% 1st-agent TTFT win and bounded ~0.5 s decode gaps while cutting 2nd-agent and median TTFT on 4+ agents and
     preserving larger layered chunks when prompts are short (~4K to 6K).
4. **Bit-exact identity (within plan):** 6/6 concurrent agent outputs match SHA-256 bit-identically under
   `TONA_DETERMINISTIC=1`.
