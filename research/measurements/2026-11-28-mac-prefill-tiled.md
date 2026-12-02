# Mac: tiled dense causal prefill attention for Ornith and Bolt (#75)

Step 3 of the coordinator's list: replace the dense prefill attention of Ornith (`attend_t` in
`kernels/qsa_prefill.metal`, 8×8 windows, 1 Q head per threadgroup, 1 of 4 simdgroups active on QK, dense bitmap
overhead) and Bolt (`attend_flat` in `kernels/mamba2.metal`, scalar token-by-token online softmax, no
`simdgroup_matrix`) with a tiled FlashAttention kernel (`kernels/attend_prefill.metal`). The Coder's QSA prefill path
(`qsa_prefill.metal`) is untouched. `TONA_METAL_PREFILL_TILED=0` selects the old kernels for A/B and quality checks.

## Design and iteration (direction tests before the plan)

- **Bolt (`attend_prefill_128`, `G = false, HD = 128, BK = 32`):** 8 simdgroups (256 threads) own 8 query tokens ×
  8 Q heads of the same KV head (64 Q-rows sharing every staged K and V tile in threadgroup memory, hitting the M1 Max
  fp32 arithmetic ridge point of ~31 FLOPs/byte). Only the 16 accumulator tiles (32 fp32 registers) live in registers;
  holding Q in registers too (`qa[16]`) caused register spilling and slowed Bolt 15K from 156.2 to 143.5 tok/s.
- **Ornith (`attend_prefill_256_g`, `G = true, HD = 256, BK = 16`):** a first version with 8 simdgroups × 256 cols
  (`acc[32]`, 64 fp32 registers/thread) spilled registers and gained only +4.3 % at 15K (285.2 to 297.4 tok/s);
  holding `qa[16]` with 4 Q heads spilled too (242.9 tok/s). Splitting the 256 head dimensions across 2 D-halves of
  128 cols each (16 simdgroups = 512 threads = all 8 Q heads × 2 D-halves, `acc[16]` only, no `qa[]`, overlapping the
  V tile load with the softmax step) eliminated spilling and kept all 64 Q-rows sharing each KV tile, raising Ornith
  15K in the 1-round direction test from 285.2 to 371.1 tok/s (+30.1 %) and 4K from 439.4 to 488.3 tok/s (+11.1 %).
- **Causal tile skipping and cut invariance:** KV tiles are aligned to absolute positions `0, BK, 2*BK, ...` and the
  loop terminates at `c0 <= last_pos` (`pos0 + t0 + valid_t - 1`), skipping all fully masked upper-triangle KV tiles.
  On diagonal tail tiles past an earlier token's position, `m`, `l` and `acc` receive exact identity updates (`f = 1`,
  `p = 0`), so every token produces byte-identical output regardless of chunk cut boundaries.

### Prior art

- [mlx #4983 Skip fully masked KV tiles in Metal SDPA prefill](https://github.com/ml-explore/mlx/pull/4983), status:
  open/merged (KW 48 scan). Adopted: terminate the KV tile loop at the maximum causal position of the query tile
  (`c0 <= last_pos`) so upper-triangle KV tiles are never loaded or scored.
- [FlashAttention-2, arXiv 2307.08691](https://arxiv.org/abs/2307.08691), status: read. Adopted: online softmax with
  tiled K/V staging in threadgroup memory, deferred output normalization, and skipping rescaling when the running
  row maximum does not increase (`any_rescale`).

Search: coordinator KW 48 scan (GitHub PRs, `ml-explore/mlx`) and `research/papers.md`; window:
2025-11-28..2026-11-28 (12 months); sources: arXiv, GitHub PRs, `docs/backends/metal.md`.

## Plan (written before the runs)

### 1. Correctness and cut invariance (`work/prefill-checks.sh`)

- **Scope**: `TONA_DETERMINISTIC=1`, `work/build/mtp/tona-check`:
  - `mini-ornith` and `mini-bolt`: 200-step oracle check, cut invariance (`TONA_PREFILL_CHUNK=64 --prefill 5`,
    3 random cut rounds), `TONA_METAL_PREFILL_TILED=0` vs `=1` on a 1,500-token prompt.
  - Real `ornith-1.5-35b-a3b` (Q4_K_M) and `nemotron-bolt-74b-a9b-24gb` (24 GB): 1,500-token prompt, 24 steps against
    the CPU oracle (`--ref 24`) with `p0` and `p1`; cut invariance (`TONA_PREFILL_CHUNK=64 --ref 4 --prefill 5`) with
    both `p0` and `p1`; Ornith MTP prefill vs fill (`--mtp embedded`, 256 calls).
- **Expectation**: 100 % top-1 match against CPU reference everywhere; `state byte-equal` across every random cut
  round; prefill-vs-decode mean `|d nll|` on the same ~1e-4 scale as the old kernels with 0 regressions; Ornith MTP
  256 of 256 picks equal.

### 2. Prefill A/B benchmark (`work/prefill-ab.sh`)

- **Scope**: `work/build/mtp/tona-bench` (`TONA_DETERMINISTIC=1`, `-d 4 -b 1 -r 3 --ctx 16384`, 1 warmup + 3 counted
  rounds per arm) on `ornith-1.5-35b-a3b` (Q4_K_M) and `nemotron-bolt-74b-a9b-24gb` (24 GB) at `p = 4096` and
  `p = 15000`, comparing `TONA_METAL_PREFILL_TILED=0` (old) against `=1` (new) in the same build. Expected duration:
  about 25 minutes.
- **Expectation** (from the 1-round direction tests above):
  - Ornith 4K prefill: old 430–445 tok/s, new 475–500 tok/s (**+8 to +15 %**).
  - Ornith 15K prefill: old 280–292 tok/s, new 355–385 tok/s (**+25 to +35 %**).
  - Bolt 4K prefill: old 150–158 tok/s, new 164–174 tok/s (**+7 to +13 %**).
  - Bolt 15K prefill: old 115–122 tok/s, new 150–162 tok/s (**+28 to +36 %**).
  - Decode rates (`-d 4`): unchanged within noise (decode kernels untouched).
  - Any point outside its interval is a finding.
- **Active tooling**: `TONA_DETERMINISTIC=1` in both arms; `TONA_METAL_PREFILL_TILED=0` in A and `=1` in B;
  `hw_report.py` and `quiet_check.py` before and after; no profiler. HOME and TMPDIR in `work/tmp/`.

### 3. Rule-3 prefill quality check (`TONA_METAL_PREFILL_TILED=0` vs `=1`)

- **Scope**: Because `attend_prefill.metal` changes the f32 summation order relative to `attend_t` (Ornith) and
  `attend_flat` (Bolt), compare `p0` vs `p1` sequentially (`TONA_DETERMINISTIC=1`, one 22 GB backend resident at a
  time) over 10,000 predicted prefill tokens each of `work/quality/code.txt` and `work/quality/shell.txt`
  (`--ctx 10240`) via `Backend::prefill(..., &nll)`, plus 256 teacher-forced post-prefill decode tokens at 10K depth
  for KL and top-1 agreement of the accumulated state. Block bootstrap (`blocks = 64, draws = 4000, seed = 1`,
  identical to `scripts/nll-compare.py`).
- **Thresholds** (`docs/backends/README.md#checks`, item 2): upper end of 95 % CI on mean Δ(−log p) below 0.01 nats:
  pass; mean < 0.01 with upper end ≥ 0.01: undecided; mean ≥ 0.01: fail.
- **Expectation**: pure f32 summation reordering; mean Δ(−log p) within ±0.0005 nats (95 % upper end far below 0.01),
  post-prefill top-1 > 99 %, KL < 0.001.

## Results (2026-11-28)

### 1. Correctness and cut invariance (`work/prefill-checks.sh`, `TONA_DETERMINISTIC=1`)

| Check | Result |
|---|---|
| `mini-ornith` 200 steps vs CPU ref; cut invariance (`TONA_PREFILL_CHUNK=64`, seed 5) | 207 of 207 top-1 (`9.14e-06`); 40 / 46 / 46 cuts **state byte-equal**; prefill vs decode 655 of 655 top-1 (`9.46e-06`), 0 tokens > 0.01 |
| `mini-bolt` 200 steps vs CPU ref; cut invariance (`TONA_PREFILL_CHUNK=64`, seed 5) | 208 of 208 top-1 (`6.31e-07`); 39 / 45 / 43 cuts **state byte-equal**; prefill vs decode 627 of 627 top-1 (`5.89e-07`), max `\|d nll\|` `9.00e-05` (old `1.12e-04`), 0 tokens > 0.01 |
| Real Ornith, 1,948-token prompt, 24 steps vs CPU ref (`p0` and `p1`) | 24 of 24 top-1 (`2.22e-06` in both) |
| Real Ornith cut invariance (`TONA_PREFILL_CHUNK=64`, seed 5) | 40 / 45 / 44 cuts **state byte-equal**; prefill vs decode mean `1.43566` vs `1.43712` (`452` tokens > 0.01 vs old `458`; same `647/652` post-prefill steps as old `p0`) |
| Real Bolt, 1,864-token prompt, 24 steps vs CPU ref (`p0` and `p1`) | 24 of 24 top-1 (`3.23e-07` in both) |
| Real Bolt cut invariance (`TONA_PREFILL_CHUNK=64`, seed 5) | 38 / 43 / 43 cuts **state byte-equal**; prefill vs decode mean `1.42083` vs `1.42118`, mean `\|d\|` `4.67e-03` (old `4.89e-03`; same `623/624` post-prefill steps as old `p0`) |
| Real Ornith MTP (`--mtp embedded`, prefill vs fill) | 256 of 256 picks equal (top-5 relative deviation median `7.47e-07`, worst `2.83e-06`) |

Every correctness and cut-invariance check passes as planned.

### 2. Prefill A/B benchmark (`work/prefill-ab.sh`, 2026-11-28 13:48 to 14:15)

Conditions: build `work/build/mtp` on top of `93db1bea`; `hw_report.py` before (13:48:58): Apple M1 Max (10 threads,
32.0 GiB unified memory, macOS 27.0.1), load average 1.26 / 1.47 / 1.78, other programs 6.3 % of all threads, quiet
check **ok**; after (14:14:54): load average 1.49 / 1.21 / 1.15, other programs 11.9 % of all threads, quiet check
`warning` (11.0 % CPU; spread across all 3 rounds per point is at most 0.05 %, so no disturbance). Raw `tona-bench`
logs and test conditions in `2026-11-28-mac-prefill-tiled-logs/`.

| Model / Context | Old prefill (`t=0`, tok/s) | New prefill (`t=1`, tok/s) | Prefill change | Decode (`-d 4`, `t=0` / `t=1`, tok/s) | Plan |
|---|---:|---:|---:|---:|---|
| Ornith 4K (`p=4096`) | 439.64 (439.58–439.79) | **488.49** (488.34–488.60) | **+11.1 %** | 35.03 / 35.26 | **in plan** (+8 to +15 %) |
| Ornith 15K (`p=15000`) | 285.15 (285.09–285.23) | **370.93** (370.83–370.94) | **+30.1 %** | 28.94 / 29.13 | **in plan** (+25 to +35 %) |
| Bolt 4K (`p=4096`) | 154.46 (154.42–154.47) | **168.83** (168.80–168.84) | **+9.3 %** | 19.16 / 19.30 | **in plan** (+7 to +13 %) |
| Bolt 15K (`p=15000`) | 118.53 (118.52–118.55) | **156.27** (156.23–156.27) | **+31.8 %** | 17.63 / 17.68 | **in plan** (+28 to +36 %) |

Read against the plan: every prefill median and percentage gain lands inside its planned interval with < 0.05 %
round-to-round spread, and decode rates are unchanged. The quadratic depth slope drops by ~2.0× on Ornith (from
+1.23 to +0.65 ms/tok between 4K and 15K) and by ~4.1× on Bolt (from +1.97 to +0.48 ms/tok between 4K and 15K).

### 3. Rule-3 prefill quality check (`work/prefill-quality.sh`, 2026-11-28 14:17 to 14:27)

Conditions: `tona-width-nll --prefill --seq ... --tail-out ...`, `TONA_DETERMINISTIC=1`, A = `TONA_METAL_PREFILL_TILED=0`,
B = `TONA_METAL_PREFILL_TILED=1`, sequential (one 22 GB backend resident at a time). `hw_report.py` before (14:17:45):
load average 1.06 / 1.28 / 1.19, other programs 5.4 % of all threads, quiet check **ok**; after (14:26:43): load
average 0.65 / 0.84 / 0.99, other programs 14.9 % of all threads, quiet check `warning` (11.8 % CPU; determinism and
quality run, not timing). Duration: 3.1 min Ornith, 5.8 min Bolt. Logs and per-token dumps in
`2026-11-28-mac-prefill-tiled-logs/quality/`.

#### 10,000-token prefill `−log p` (`Backend::prefill(..., &nll)`, block bootstrap `blocks=64, draws=4000, seed=1`)

| Model | Text | Tokens | Mean Δ(−log p) B − A [95 % CI] | Verdict |
|---|---|---:|---|---|
| Ornith (`attend_prefill_256_g` vs `attend_t`) | code | 10,000 | +0.0002 [−0.0006, +0.0011] | **pass** |
| Ornith (`attend_prefill_256_g` vs `attend_t`) | shell | 10,000 | +0.0006 [−0.0001, +0.0013] | **pass** |
| Bolt (`attend_prefill_128` vs `attend_flat`) | code | 10,000 | +0.0002 [−0.0002, +0.0006] | **pass** |
| Bolt (`attend_prefill_128` vs `attend_flat`) | shell | 10,000 | +0.0001 [−0.0003, +0.0005] | **pass** |

#### Post-10K prefill continuation tail (256 tokens at depth 10K, `scripts/nll-compare.py`)

| Model | Text | Tokens | Mean Δ(−log p) [95 % CI] | KL [95 %] (p99) | Top-1 equal | Verdict |
|---|---|---:|---|---|---:|---|
| Ornith | code tail | 256 | −0.0005 [−0.0023, +0.0012] | 0.00178 [0.00130, 0.00243] (0.0246) | 98.44 % | **pass** |
| Ornith | shell tail | 256 | +0.0006 [−0.0009, +0.0021] | 0.00030 [0.00013, 0.00054] (0.0051) | 99.61 % | **pass** |
| Bolt | code tail | 256 | +0.0002 [−0.0021, +0.0022] | 0.00025 [0.00007, 0.00052] (0.0025) | 99.61 % | **pass** |
| Bolt | shell tail | 256 | −0.0012 [−0.0029, +0.0000] | 0.00012 [0.00007, 0.00017] (0.0015) | 99.61 % | **pass** |

Read against the plan:

- **All four 10K prefill texts and all four post-10K continuation tails pass Rule 3:** every 95 % upper bound is at
  most +0.0013 nats on the 10K prefill (~8× below 0.01) and +0.0022 nats on the 256-token 10K tails; every CI spans 0.
- **Note against the tight plan expectation:** Ornith `code` tail at 10K depth has KL 0.00178 and top-1 98.44 % (4 of
  256 tokens flipped; expected KL < 0.001, top-1 > 99 %) and Ornith `shell` 10K mean Δ is +0.00059 (expected ±0.0005).
  Small f32 attention differences accumulate over 10,000 sequential DeltaNet recurrence steps and occasional MoE router
  ties; in the 1,948-token prefill-vs-decode oracle check above, `attend_prefill_256_g` is actually slightly closer to
  exact decode than `attend_t` (452 vs 458 tokens over 0.01).

## State (2026-11-28, step 3 complete)

- **Done**: tiled dense causal prefill attention (`kernels/attend_prefill.metal`, kill-switch
  `TONA_METAL_PREFILL_TILED=0`, Coder QSA untouched), verified cut-invariant (`state byte-equal`) on mini and real
  Ornith and Bolt, 4K/16K prefill A/B complete (+11.1 / +30.1 % Ornith, +9.3 / +31.8 % Bolt), Rule-3 10K prefill +
  post-10K tail quality check passed on both models, `BENCHMARKS.md` updated.
- **Next**: step 4 (`#82` Metal `multi` cost table) and re-measuring Bolt 64K/128K anchors when scheduled.
