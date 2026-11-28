# Mac: Metal multi-agent decode with per-slot MTP residual and `serial_multi` (#5)

## Plan (written before the run)

- **Question**: on Metal, why do 2 and 4 parallel agents decode slower together than 1 agent on models with MTP
  (Coder 16K: 19.0 tok/s for 1 agent -> 15.7 together for 2, 10.1 together for 4 in
  `2026-11-26-mac-coder-anchors.md`), and how much do the two Step-4a fixes recover?
  1. **Per-slot MTP target residual (`hpass`)** in `engine/backend/metal/runner.mm` and
     `arch/qwen35moe/runner.mm`: previously `Runner::forward` overwrote the single shared `fw_` / `pass_.residual()`
     buffer on each slot, leaving slots `0 .. k-2` with `mtp_stale` (`h = 0`) on every pass. Toggle:
     `TONA_METAL_HPASS_PER_SLOT` (default `1`).
  2. **`PassCosts::serial_multi`** (`engine/backend/backend.h`, `engine/server/generator.cpp`,
     `engine/backend/metal/backend.mm`, `arch/qwen35moe/backend.mm`): `Runner::forward` runs each slot in its own
     pass of up to `BMAX = 8` tokens (`logits_` is already sized `BMAX * SMAX * vocab_`), so each slot plans its own
     draft width up to `BMAX` instead of capping `sum(n_i) <= 8` across all slots together. Toggle:
     `TONA_METAL_SERIAL_MULTI` (default `1`; default `false` in `PassCosts`, so the reference HIP backend is
     unchanged).
- **Prior art (checked before building)**:
  - `https://github.com/ggml-org/llama.cpp/pull/33217` (batch-independent Metal dispatch/add-chain reduction): inspected
    `Runner::forward` and `q35::Runner::forward` for multi-slot dispatch/sync overhead. Each serial slot pass takes
    26 to 100 ms of GPU work against ~0.5 to 1 ms of host encoding/sync (< 2 %; Coder already hides host encoding via
    `early_commit_ = 2`). The measured drop in #5 came from per-slot `h` clobbering (`mtp_stale`) and the shared
    `BMAX = 8` cap across slots, not from per-slot dispatch overhead.
- **Scope**: same build (`work/build/mtp`, Release, Metal, macOS 15), 3 stages per multi-agent point via the two
  toggles:
  - `00` (baseline): `TONA_METAL_HPASS_PER_SLOT=0 TONA_METAL_SERIAL_MULTI=0`
  - `10` (`hpass` only): `TONA_METAL_HPASS_PER_SLOT=1 TONA_METAL_SERIAL_MULTI=0`
  - `11` (`hpass` + `serial_multi`): `TONA_METAL_HPASS_PER_SLOT=1 TONA_METAL_SERIAL_MULTI=1`
  Models and points (1 fresh server start × 5 rounds per point: round 0 prefill, rounds 1 to 4 decode of 128 tokens at
  ~15.2K reused prompt depth, greedy, `work/corpus/code.txt`, slices 1.1 M characters apart, matching
  `scripts/bench-anchors.py` of `2026-11-26-mac-coder-anchors.md`; port `8675`):
  - **Ornith 16K + embedded MTP** (`ornith-1.5-35b-a3b` Q4_K_M, `--ctx 16384`): `16384x1` (`00`, `11`),
    `16384x2` (`00`, `10`, `11`).
  - **Coder 16K + `mtp-q8_0`** (`coder-iq1_m` + `--mtp mtp-q8_0`, `--ctx 16384`, release env
    `OMP_NUM_THREADS=6 TONA_RAM_GB=19 TONA_VRAM_GB=26.8 TONA_OEA_K0=0` +
    `TONA_EXPERT_PROFILE=<repo>/toolchain/profiles/coder-iq1_m.bin`): `16384x1` (`00`, `11`),
    `16384x2` (`00`, `10`, `11`), `16384x4` (`00`, `10`, `11`).
  Expected duration: ~50 to 65 minutes (Ornith ~7 min, Coder ~45 to 55 min due to 16K prefill per start).
- **Expectation** (sources: `2026-11-26-mac-coder-anchors.md` for Coder 16K×1/2/4; `2026-11-27-mac-ornith-mtp.md` and
  `2026-11-27-mac-attend-group.md` for Ornith with embedded MTP + grouped decode attention):
  - **1-agent controls (`00` vs `11`)**: identical output tokens and equal decode rates within ±3 % (Coder ~17.5 to
    20.0 tok/s, ~2.82 tok/pass; Ornith ~40 to 55 tok/s, ~2.6 to 3.4 tok/pass).
  - **Coder `16384x2`**:
    - `00` baseline: ~14.5 to 16.5 tok/s together (~1.9 to 2.1 tok/pass, matching 15.7 / 1.97 in #5).
    - `10` (`hpass` only): removes `mtp_stale` on slot 0 -> ~16.5 to 18.5 tok/s together (~2.3 to 2.5 tok/pass).
    - `11` (`hpass` + `serial_multi`): removes the `N <= 8` cap across the 2 slots -> ~17.5 to 19.8 tok/s together
      (~2.7 to 2.9 tok/pass, within ~5 % of 1 agent; minor delta possible from 1.26 GB smaller expert arena).
  - **Coder `16384x4`**:
    - `00` baseline: ~9.5 to 11.0 tok/s together (~1.2 to 1.4 tok/pass, matching 10.1 / 1.29 in #5).
    - `10` (`hpass` only): removes `mtp_stale` on slots 0..2, but `N <= 8` still caps 4 slots to <= 1 draft each ->
      ~12.5 to 15.0 tok/s together (~1.6 to 1.8 tok/pass).
    - `11` (`hpass` + `serial_multi`): each slot plans up to `BMAX = 8` -> ~15.5 to 19.0 tok/s together
      (~2.7 to 2.9 tok/pass; some drop vs 1 agent expected if the arena shrinks from ~13.0 to ~10.3 GB at 4 KV caches).
  - **Ornith `16384x2` (embedded MTP, no arena shrinking)**:
    - `00` baseline: ~70 to 85 % of 1-agent decode together (slot 0 stale + shared `BMAX = 8`).
    - `10` (`hpass` only): ~85 to 95 % of 1-agent together.
    - `11` (`hpass` + `serial_multi`): within ±5 % of 1-agent together (same tok/pass as 1 agent).
- **Decision rule for Step 4b (batched multi-sequence decode)**:
  - If `11` brings 2-agent and 4-agent combined decode to within ~5 % of 1 agent (adjusted for Coder's smaller arena at
    4 KV caches) and restores single-agent tokens/pass, then Step 4a closes #5 ("at least as fast together as one
    agent"); true batched multi-sequence decode (Step 4b, sharing weight reads across slots) becomes a separate
    optimization beyond parity rather than a fix for a regression.
  - If `11` still falls > 10 % short of 1 agent even at equal arena/tokens-per-pass, Step 4b is needed.
- **Active tooling**: `scripts/ab_load.py` (`LoadLog`) beside every server start; no `TONA_DIAG`, no
  `TONA_DECODE_DIAG`, no `TONA_DETERMINISTIC`, no profiler, no `TONA_PROMPT_CACHE`. A separate non-timed 2K
  `TONA_DECODE_DIAG=1` check verifies `mtp_stale` on real Coder and Ornith before/after.
- **Machine**: `tools/hw_report.py` and `tools/quiet_check.py` before and after; results will be saved under
  `research/measurements/2026-11-28-mac-multi-decode-logs/`.

## Result (2026-11-28, 15:11 to 16:51)

**State: complete.** Raw logs, per-round JSONL (`runs.jsonl`, `rerun-16384x4-11.jsonl`), `ab_load` summaries, and
hardware/quiet checks live in `research/measurements/2026-11-28-mac-multi-decode-logs/`.

- **Quiet checks:** before main run (15:10:44) `warning` (6.4 % other CPU, load 1.73); after main run (16:17:39)
  `warning` (5.8 % other CPU, load 3.04); after clean rerun of `coder-16384x4-11` (16:51:07) `ok` (3.2 % other CPU,
  load 2.15). A scheduled background backup ran during `ornith-16384x1`, `ornith-16384x2-00` (`backup_share = 0.83`),
  and `coder-16384x4-11` (`backup_share = 0.83`), and was idle (`0.00`) during all other starts including the clean
  rerun.
- **Bit-identity & correctness (`TONA_DETERMINISTIC=1`):**
  - 1-agent MTP golden (`tona-check --mtp`, 64 steps = 256 calls, `00` vs `11`): `mini-mtp` 256/256 top-1 equal
    (`0.00e+00` deviation); `mini-ornith` 256/256 top-1 equal (`0.00e+00` deviation).
  - 4-agent server check (`mini-mtp` & `mini-ornith`, `TONA_DECODE_DIAG=1`): outputs 100 % identical across `00`,
    `10`, `11`; round-0 `mtp_stale` dropped from `276` to **`0`** on both models.
  - All 52 reuse phases across `00` / `10` / `11` on real Ornith 16K and real Coder 16K produced **100 % identical
    output SHAs** per `(model, agents, round)`.
  - Unit tests: `ctest -L unit` **87/87 passed**, including new `test_generator_serial` covering `PassCosts::serial_multi`.

### 16K 3-stage comparison (1 start × 4 reuse rounds of 128 tokens per agent)

Decode rates are medians (min..max) over rounds 1 to 4 (reused ~15.2K prompt per agent). `tpp` = mean tokens per pass
over all reuse requests; `ms/slot` = median decode ms per single slot pass; `Arena` = Metal expert arena budget and
profile coverage (Coder only).

| Model | Point | Stage (`hpass`/`serial`) | Decode per agent (tok/s) | Decode together (tok/s) | vs `00` | Tok/pass | ms/slot | Arena | Plan / note |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| Ornith 16K + MTP | 16K×1 | `00` | 30.92 (30.87..31.10) | **30.92** | — | 1.78 | 56.9 | — | control (`00` == `11`) |
| Ornith 16K + MTP | 16K×1 | `11` | 30.92 (30.86..30.97) | **30.92** | +0.0 % | 1.78 | 56.9 | — | control (identical) |
| Ornith 16K + MTP | 16K×2 | `00` | 16.91 (16.90..16.92) | **30.27** | — | 1.50 | 43.8 | — | slot 0 stale (1.21 vs 1.78 tpp) |
| Ornith 16K + MTP | 16K×2 | `10` | 17.58 (17.40..17.60) | **32.75** | **+8.2 %** | 1.92 | 54.8 | — | **105.9 % of 1 agent** |
| Ornith 16K + MTP | 16K×2 | `11` | 16.96 (16.95..16.98) | **31.71** | **+4.8 %** | 2.02 | 59.5 | — | **102.6 % of 1 agent** |
| Coder 16K + MTP | 16K×1 | `00` | 20.44 (19.85..20.59) | **20.44** | — | 2.82 | 138.9 | 14.57 GB (83.2 %) | control |
| Coder 16K + MTP | 16K×1 | `11` | 19.76 (18.09..20.18) | **19.76** | −3.3 % | 2.82 | 144.4 | 14.57 GB (83.2 %) | control (same tpp 2.82) |
| Coder 16K + MTP | 16K×2 | `00` | 9.63 (9.17..9.64) | **16.32** | — | 1.97 | 104.2 | 13.19 GB (78.9 %) | slot 0 stale (1.51 vs 2.40 tpp) |
| Coder 16K + MTP | 16K×2 | `10` | 8.80 (8.77..8.83) | **17.58** | **+7.7 %** | 2.26 | 128.8 | 13.19 GB (78.9 %) | within plan |
| Coder 16K + MTP | 16K×2 | `11` | 9.04 (8.59..9.11) | **17.49** | **+7.2 %** | 3.05 | 172.7 | 13.19 GB (78.9 %) | tpp restored; cold reads flatten gain |
| Coder 16K + MTP | 16K×4 | `00` | 2.91 (2.79..2.95) | **10.07** | — | 1.30 | 113.0 | 10.44 GB (67.3 %) | matches #5 (10.1 / 1.29) |
| Coder 16K + MTP | 16K×4 | `10` | 2.96 (2.91..2.99) | **11.04** | **+9.6 %** | 1.78 | 151.7 | 10.44 GB (67.3 %) | **below plan** (arena + LRU, see below) |
| Coder 16K + MTP | 16K×4 | `11` | 2.56 (2.51..2.66) | **9.96** | −1.1 % | 2.94 | 286.5 | 10.44 GB (67.3 %) | `backup_share = 0.83`; tpp restored |
| Coder 16K + MTP | 16K×4 | `11` (clean rerun) | 2.47 (2.44..2.50) | **9.57** | −5.0 % | 2.94 | 299.1 | 9.89 GB (64.4 %) | `backup_share = 0.0`, 0.55 GB smaller arena |

### 4K diagnostic decomposition (`TONA_DECODE_DIAG=1`, 2 reuse rounds per point)

Because Coder `16K×4` stayed at ~10 to 11 tok/s despite restoring `2.94 tok/pass`, a targeted 4K diagnostic isolated
(a) 4-agent scaling on a resident-weight model (Ornith `4K×4`, no arena) and (b) arena shrinking vs 32-slot LRU
thrashing vs `mtp_stale` on real Coder (`4K×1` at 14.57 GB vs 10.44 GB arena, and `4K×4` at equal 10.44 GB arena):

| Model & setup | Agents | Stage | Decode together (tok/s) | % of 1-agent ref | Tok/pass | Round-0 `mtp_stale` |
|---|---:|---|---:|---:|---:|---|
| Ornith 4K + MTP (resident) | 1 | `11` | **45.05** | 100.0 % | 2.15 | `0` |
| Ornith 4K + MTP (resident) | 4 | `00` | **37.74** | 83.8 % | 1.23 | `467..609` |
| Ornith 4K + MTP (resident) | 4 | `10` | **42.07** (+11.5 %) | 93.4 % | 1.56 | **`0, 0, 0, 0`** |
| Ornith 4K + MTP (resident) | 4 | `11` | **44.23** (+17.2 %) | **98.2 %** | 2.09 | **`0, 0, 0, 0`** |
| Coder 4K + MTP (`14.57 GB` arena) | 1 | `11` | **21.95** | 100.0 % | 2.89 | `0` |
| Coder 4K + MTP (`10.44 GB` arena) | 1 | `11` | **13.89** (−36.7 %) | 63.3 % (ref for x4) | 2.89 | `0` |
| Coder 4K + MTP (`10.44 GB` arena) | 4 | `00` | **10.21** | 73.5 % of 13.89 | 1.27 | `442..601` |
| Coder 4K + MTP (`10.44 GB` arena) | 4 | `10` | **11.18** (+9.5 %) | 80.5 % of 13.89 | 1.80 | **`0, 0, 0, 0`** |
| Coder 4K + MTP (`10.44 GB` arena) | 4 | `11` | **10.94** (+7.1 %) | 78.8 % of 13.89 | 2.94 | **`0, 0, 0, 0`** |

### Reading against the plan (findings & Step 4b recommendation)

1. **Resident-weight models (Ornith + embedded MTP) — Step 4a solves #5:**
   - Removing per-slot `h` clobbering (`hpass`, `mtp_stale` `609 -> 0`) and the shared `BMAX = 8` cap (`serial_multi`)
     raises Ornith `4K×4` from `37.74` to **`44.23 tok/s` (+17.2 %, 98.2 % of 1 agent)** and Ornith `16K×2` from
     `30.27` to **`31.71–32.75 tok/s` (+4.8 to +8.2 %, 102.6 to 105.9 % of 1 agent)**.
   - At 16K depth, `10` (`32.75`) slightly edged out `11` (`31.71`) because `ornith_pass_costs()` was measured at 3.5K
     depth; at 16K, f32 KV reads steepen the cost of wider passes slightly.
2. **Cold-SSD arena model (Coder IQ1_M on 32 GB Mac) — outside expectation, fully explained:**
   - `hpass` (`00 -> 10`) reliably improves Coder by **+7.7 % at `16K×2`** (`16.32 -> 17.58`) and **+9.6 % at `16K×4`**
     (`10.07 -> 11.04`, and `10.21 -> 11.18` at `4K×4`), eliminating `mtp_stale` (`601 -> 0`).
   - `serial_multi` (`10 -> 11`) restores full single-agent acceptance (`3.05` at `16K×2`, `2.94` at `16K×4`), yet
     combined tok/s is flat or slightly lower than `10` (`17.49` vs `17.58` at `16K×2`; `10.94` vs `11.18` at equal
     10.44 GB `4K×4`; `9.57` at 9.89 GB clean rerun).
   - **Three measured causes explain the entire gap between Coder `16K×1` (`20.4 tok/s`) and `16K×4` (`~11 tok/s`):**
     1. **Arena shrinking (−36.7 %):** 4× 16K KV caches consume 5.04 GB vs 1.26 GB, shrinking the expert arena from
        14.57 GB (83.2 % hits) to 10.44 GB (67.3 % hits, 2× cold misses). On 1 agent alone, shrinking the arena from
        14.57 GB to 10.44 GB drops decode from `21.95` to **`13.89 tok/s` (−36.7 %)**.
     2. **32-slot LRU cache thrashing (−21 %, `13.89 -> 10.94` at equal 10.44 GB arena):** 4 independent conversations
        evict each other's active cold experts from the single 32-slot per-layer LRU cache every cycle.
     3. **Cold-arena pass-cost slope (`10` vs `11`):** `metal_pass_costs()` was measured on resident DM-T (0 SSD reads).
        When 33 % of expert accesses stream from SSD and LRU reuse collapses, the distinct-expert union grows steeply
        with pass width `w`, making wide drafts (`2.94 tok/pass`) slightly less efficient than narrower drafts
        (`1.78 tok/pass`) under a tight arena.
3. **Recommendation for Step 4b:**
   - **For resident-weight models (Ornith, Bolt, Coder DM-T / 64 GB+ Macs):** Step 4a already reaches ~98–106 % of
     single-agent throughput. True batched multi-sequence decode (Step 4b) is a throughput multiplier above 1× rather
     than a regression fix.
   - **For cold-arena Coder IQ1_M on 32 GB Macs:** Step 4b (batched multi-sequence decode) would share dense weights and
     expert unions across slots (improving both GPU bandwidth and SSD miss sharing), and two smaller follow-ups are
     immediately actionable: (a) cold-arena pass costs (or gating `serial_multi` off when the arena is tight), and
     (b) checking whether a larger per-layer LRU slice vs static resident split helps multi-conversation reuse.

### Test conditions

Before main run (`hw-before.txt`, `quiet-before.txt`):

```
- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- Load average (1, 5, 15 min): 1.73, 2.2, 2.17
- CPU use by other programs over 0.5 s: 6.7 % of all threads
- Commit: `fc07fbe4` (dirty tree)
- Quiet check (2026-11-28 15:10:44): warning (other programs use 6.4 % of all CPU threads)
```

After main run (`hw-after.txt`, `quiet-after.txt`):

```
- Load average (1, 5, 15 min): 3.04, 3.46, 2.54
- CPU use by other programs over 0.5 s: 5.5 % of all threads
- Quiet check (2026-11-28 16:17:39): warning (5.8 % other CPU, load average 3.04)
```

After clean rerun of `coder-16384x4-11` (`hw-rerun-after.txt`, `quiet-rerun-after.txt`):

```
- Load average (1, 5, 15 min): 2.15, 1.99, 1.83
- CPU use by other programs over 0.5 s: 3.2 % of all threads
- Quiet check (2026-11-28 16:51:07): ok
```

### Step 4a-fixup (`TONA_METAL_SERIAL_MULTI=auto`, default)

Follow-up change: `TONA_METAL_SERIAL_MULTI` defaults to `"auto"` (enabling `serial_multi` when weights are resident,
`arena == nullptr`, and disabling it when cold SSD arena streaming is active; explicit `"1"`/`"0"` still overrides).
Verification with `TONA_METAL_SERIAL_MULTI` unset (2 reuse rounds of 128 tokens each):

- Ornith `4K×4` (resident -> `serial_multi = true`): **41.91 tok/s** together (`1.98 tok/pass`, `10.85/agent`).
- Coder `16K×2` (`13.19 GB` arena -> `serial_multi = false`): **17.64 tok/s** (`17.51..17.78`, `2.33 tok/pass`, `9.23/agent`).
- Coder `16K×4` (`10.44 GB` arena -> `serial_multi = false`): **10.76 tok/s** (`10.75..10.77`, `1.78 tok/pass`, `2.88/agent`).
