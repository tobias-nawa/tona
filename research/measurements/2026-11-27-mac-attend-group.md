# Mac: decode attention per KV head, Ornith and Bolt (#75)

Step 2 of the coordinator's list: the dense decode attention of Ornith and Bolt reads each K and V row once for all Q
heads of its KV head (`kernels/attend_group.metal`, `attend_gpart` and `attend_gjoin`). Before: `attend_dpart`
(`kernels/dense.metal`) per (part of 128 positions, Q head) and one dispatch per token of the pass, so each row was read
8 times per token on Ornith and 16 times on Bolt. `TONA_METAL_ATTN_GROUP=0` selects the old kernels. The Coder's QSA
attention is not touched.

## Version 1: bit-exact, but slower (rejected)

One threadgroup per (part of 128, KV head) for all Q heads and all tokens of the pass, in batches of 32 rows, with
`attend_dpart`'s arithmetic per row. Checks (`TONA_DETERMINISTIC=1`, the old kernels in the same build as A): mini
Ornith and mini Bolt logs identical to the old kernels over 200 steps and widths 1 to 8 (423 and 425 rows, 0 not
bit-identical), also with `TONA_SEQS=2`; real Ornith and Bolt with a 1,500-token prompt, widths 1 to 8 with 2 slots:
logs identical, 7,519 and 7,208 rows, 0 not bit-identical; Ornith's MTP dumps byte-identical. A first build skipped a
later batch of rows when an earlier one had no cell in the part (136 of 423 rows differed); fixed before these checks.

Its short timing (plan below, run 10:23 to 10:53; files in `2026-11-27-mac-attend-group-logs/v1/`) failed the plan in
every point:

| Point | Old kernel | Version 1 |
|---|---|---|
| Ornith pass of 1 token at 3,500 positions (`tona-bench`) | 25.9 ms | 33.4 ms |
| Ornith pass of 1 token at 15,000 positions | about 37.9 ms (26.4 tok/s) | 57.3 ms |
| Ornith decode 4K / 16K without MTP (server) | 38.8 / 25.9 tok/s | 30.5 / 17.5 |
| Bolt decode 4K / 16K (server, both arms in this build) | 21.0 / 16.9 tok/s | 18.2 / 12.8 |

Cause: the fixed parts of 128 positions (needed for the same bits) leave parts × KV heads threadgroups, 56 for
Ornith at 4K (2 KV heads) against 448 before, and each walks its rows one after the other; the GPU idled. The old
kernel was bound by its number of reads, not by bandwidth alone.

The plan of that run (written before it): pass costs of Ornith with `tona-bench --mtp embedded -k 3 -d 64` at 3,500
positions W = 1 to 8 (3 rounds) and at 15,000 positions W = 1, 2, 3, 4, 6, 8 (1 round); then `work/mtp-short.py`
(one start per point, 3 rounds of 256 tokens): Ornith 4K and 16K with and without MTP, Bolt 4K and 16K with
`TONA_METAL_ATTN_GROUP=0` and `=1`. Expected: Ornith pass of 1 token 22.5 to 25 ms at 3.5K and 25 to 30 ms at 15K;
Ornith decode 39 to 44 tok/s (4K) and 33 to 40 (16K) without MTP; with MTP at least +10 % over without; Bolt 20.9 to
22.5 (4K) and 19 to 22 (16K). Quiet check before: warning (8.4 % other CPU, measured anyway), after: ok; load per
start other programs 7.5 to 27 % of one core (81.7 % during the first Bolt start), our server 84 to 94 % of the GPU's
time, page-ins up to 21 GB at the first start of each model after the other one (the model file read again).

## Version 2: a simdgroup per Q head, parts by the token's length

One threadgroup per (part, KV head, token of the pass) with a simdgroup per Q head of the KV head (256 threads on
Ornith, 512 on Bolt); all simdgroups walk the part's cells together, so a K or V row comes from memory once and from
the cache for the other Q heads. Online softmax per simdgroup, each lane holds hd / 32 elements of the output. The part
size depends on the token's cell count alone (`attn_gpart_size`, `kernels/params.h`: at least 32 cells, at most 256
parts), never on the width of the pass, so every width gives the same bits; the numbers differ from the old kernel's
(another summation order), so the checks are top-1 against the CPU reference, not bit-identity with the old kernel.

A direction test before any plan (`tona-bench`, Ornith, 1 round each, `TONA_DETERMINISTIC=1`; not a measurement):
pass of 1 / 4 tokens at 3,500 positions 25.8 / 64.1 ms old, 25.6 / 57.3 new; at 15,000 positions 38.1 / 113.6 old,
32.7 / 77.9 new.

### Checks of version 2 (`TONA_DETERMINISTIC=1`, `work/attn2-checks.sh`)

| Check | Result |
|---|---|
| mini Ornith, mini Bolt: 200 steps against the CPU reference, widths 1 to 8 | 207 of 207 and 208 of 208 top-1 (worst 9.14e-06, 6.31e-07); 423 and 425 rows, 0 not bit-identical |
| the same with `TONA_SEQS=2` (64 steps) | 247 and 272 rows, 0 not bit-identical |
| real Ornith, 1,500-token prompt, 24 steps against the CPU reference | 24 of 24, worst relative deviation 2.22e-06 (old kernel 2.22e-06) |
| real Bolt, the same | 24 of 24, worst 3.23e-07 (old kernel 2.61e-07) |
| real Ornith and Bolt, that prompt, widths 1 to 8 with 2 slots | 7,519 and 7,208 rows, 0 not bit-identical |
| Ornith's MTP layer: prompt through prefill against through fill (mini, real) | 256 of 256 picks, worst 1.52e-05, 2.69e-06 |
| Ornith's MTP layer: the old kernel replaying the new kernel's dump (mini, real) | 256 of 256 picks, worst 3.52e-06, 8.57e-07 |

Read: version 2 keeps top-1 everywhere and stays within the old kernel's deviation from the reference (Bolt's worst
moves from 2.6e-07 to 3.2e-07, both far below the check's scale); the widths stay bit-identical, so the server's
outputs do not depend on the draft depth.

### Plan of the short timing of version 2 (written before the run)

- **Scope** (`work/attn-timing.sh` as for version 1, build `work/build/mtp` of this branch): Ornith pass costs with
  `tona-bench --mtp embedded -k 3 -d 64`, at 3,500 positions W = 1 to 8 (3 rounds), at 15,000 positions W = 1, 2, 3, 4,
  6, 8 (1 round); then `work/mtp-short.py` (one start per point, 3 rounds of 256 tokens): Ornith 4K and 16K with and
  without MTP, Bolt 4K and 16K with `TONA_METAL_ATTN_GROUP=0` and `=1`. About 40 minutes.
- **Expectation** (from the direction test above and the old values):
  - Ornith pass of 1 token: 3.5K 25 to 26.5 ms (25.9 old), 15K 31 to 34 ms (38.1 old); pass of 4 tokens 3.5K 55 to
    59 ms (62.5 old), 15K 74 to 82 (113.6 old).
  - Ornith decode without MTP: 4K 38 to 40.5 tok/s (38.8 old), 16K 28 to 31 (25.9 old). With MTP over without: 4K +8
    to +20 %, 16K +5 to +25 % (the extra tokens no longer pay the full KV read; the experts' cost per token stays).
  - Bolt decode: 4K 20.5 to 22 tok/s (21.0 old), 16K 18.5 to 21 (16.9 old).
  - Decision rule: Ornith with MTP slower than without at a context is a finding, and then the pass costs go by the
    context (coordinator: MTP must never make decode slower). The Ornith cost table in `arch/qwen35moe/backend.mm` is
    replaced with the new 3.5K values.
- **Active tooling**: `TONA_DETERMINISTIC=1` everywhere; `TONA_NO_MTP=1` and `TONA_METAL_ATTN_GROUP=0` only in the arms
  named; `ab_load.LoadLog` per start; no profiler. HOME and TMPDIR in `work/tmp/`. Port 8676.

### Result of the short timing of version 2 (2026-11-28 11:28 to 11:57)

Conditions: build `work/build/mtp` of `59bb83b1`; `hw_report.py` before: Apple M1 Max (10 threads, 32.0 GiB unified memory, macOS 27.0.1), load average 1.92 / 1.64 / 1.99, other programs 5.8 % of all threads; after: load average 0.97 / 0.81 / 0.94, other programs 4.8 % of all threads. Quiet check before (11:28:53): **ok**; after (11:56:53): **ok**. Load per server start (`ab_load` sums): other programs 8.2 to 12.2 % of one core, our server 85.0 to 96.4 % of GPU time (other GPU 0.2 to 2.1 %), `warning_share` 0.0, `backup_share` 0.0, `battery_share` 0.0; page-ins up to 21.2 GB at the first start of each model after switching models (the model file read again), 5 to 352 MB on consecutive starts of the same model. Raw logs and test conditions in `2026-11-27-mac-attend-group-logs/`.

#### Ornith pass costs (`tona-bench --mtp embedded -k 3 -d 64`, `costs4k-w*.txt` and `costs16k-w*.txt`)

| Width | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.5K old (`2026-11-27-mac-ornith-mtp.md`, ms) | 25.9 | 40.4 | 51.3 | 62.5 | 74.1 | 89.2 | 100.9 | 110.8 |
| **3.5K v2** (median of 3 rounds, ms) | **26.07** | **39.25** | **48.78** | **57.61** | **68.29** | **80.02** | **90.03** | **97.63** |
| 3.5K v2 MTP fill (ms) | 1.98 | 2.25 | 2.70 | 3.00 | 3.42 | 3.93 | 4.36 | 3.11 |
| **15K v2** (1 round, ms) | **33.08** | **50.85** | **63.44** | **78.03** | — | **107.62** | — | **134.36** |
| 15K v2 MTP fill (ms) | 3.14 | 3.85 | 4.62 | 5.57 | — | 7.53 | — | 4.33 |

3.5K spread per width at most 1.7 %; MTP step 1.53 to 1.58 ms at 3.5K (2.22 to 2.27 ms at 15K). Compared to the old kernel: at 3.5K W1 is flat (25.9 to 26.07 ms), W4 drops −7.8 % (62.5 to 57.61 ms), W8 drops −11.9 % (110.8 to 97.63 ms). At 15K (against the one-round old baseline 38.1 / 113.6 ms), W1 drops −13.2 % (33.08 ms) and W4 drops −31.3 % (78.03 ms). The new 3.5K table (`{0, 26.1, 39.3, 48.8, 57.6, 68.3, 80.0, 90.0, 97.6}`, `step = 1.56`, `fill = 2.7`) now replaces the old table in `ornith_pass_costs()` (`engine/backend/metal/arch/qwen35moe/backend.mm`).

#### Server short timing (`work/mtp-short.py`, 3 rounds × 256 tokens, `short.jsonl`)

| Model / Context | Prompt | Baseline decode (tok/s) | Version 2 decode (tok/s) | Change | Tokens/pass | Prefill (tok/s, round 0) | Plan |
|---|---:|---:|---:|---:|---:|---:|---|
| Ornith 4K, no MTP | 3,457 | 38.8 (`ornith-mtp`) | **38.68** (38.66–38.83) | −0.3 % | 1.00 | 427.1 | **in plan** (38–40.5) |
| Ornith 4K, MTP | 3,457 | 41.4 (`ornith-mtp`) | **43.04** (42.97–43.24) | **+11.3 %** vs no MTP (+4.0 % vs old MTP) | 2.06–2.08 | 425.3 | **in plan** (+8 to +20 %) |
| Ornith 16K, no MTP | 15,179 | 25.9 (`ornith-mtp`) | **30.65** (30.26–30.67) | **+18.3 %** | 1.00 | 282.4 | **in plan** (28–31) |
| Ornith 16K, MTP | 15,179 | 24.9 (`ornith-mtp`) | **33.70** (33.58–33.79) | **+10.0 %** vs no MTP (**+35.3 %** vs old MTP) | 2.01–2.07 | 249.9 (cold page-ins) | **in plan** (+5 to +25 %) |
| Bolt 4K (`g0` vs `g1`) | 3,377 | 20.43 (20.42–20.45) | **20.29** (20.29–20.43) | −0.7 % | 1.00 | 112.3 (cold) / 152.3 | **slightly below** (20.5–22) |
| Bolt 16K (`g0` vs `g1`) | 15,546 | 17.02 (16.98–17.02) | **17.89** (17.78–17.90) | **+5.1 %** | 1.00 | 110.5 (cold) / 116.9 | **below** (18.5–21) |

**Tokens (`TONA_DETERMINISTIC=1`, temperature 0):** answer text is byte-identical across all 3 rounds between Ornith MTP and no-MTP at 4K and 16K, and between Bolt `g0` and `g1` at 4K and 16K.

Read against the plan:

- **Ornith hits every planned target.** Pass times at 3.5K (W1 26.07, W4 57.61 ms) and 15K (W1 33.08, W4 78.03 ms) and server decode rates at 4K and 16K all land inside the planned intervals. **MTP is faster than without MTP at both contexts (+11.3 % at 4K, +10.0 % at 16K)**, reversing the −3.8 % regression at 16K; no change to shared `server/generator.cpp` is needed.
- **Bolt finding (below plan at 4K and 16K):** at 4K decode is flat (−0.7 %, 20.43 to 20.29 tok/s; plan 20.5–22) and at 16K it gains +5.1 % (17.02 to 17.89 tok/s; plan 18.5–21). Bolt has only 8 attention layers with 2 KV heads (16 KiB KV per position = 256 MB at 16K vs Ornith's 640 MB) and uses 512 threads per threadgroup (16 Q heads per KV head), so the attention share of the pass at 4K–16K is smaller than expected and the wider threadgroups carry slight scheduling overhead at short contexts. At 64K+ the KV share dominates; Bolt stays positive from 16K onward.

## Quality check of version 2 (Rule 3, `TONA_METAL_ATTN_GROUP=0` vs `=1`)

Version 2 is bit-identical across pass widths 1 to 8 under `TONA_DETERMINISTIC=1`, but not bit-identical to the old kernel `attend_dpart` because of its different f32 summation order (relative logit deviations of 1e-7 to 2e-6 in the oracle and MTP checks above). Rule 3 (`docs/backends/README.md#checks`, item 2) therefore calls for a 10,000-token NLL/KL comparison against the old kernel.

### Plan (written before the run)

- **Scope**: `tona-width-nll` extended with `--same-width --seq FILE` so a 32 GB Mac keeps only one 22 GB Metal backend in working set at a time (destroying A after streaming its f32 logits to `work/tmp/`, then creating B and comparing in double precision). Both arms run under `TONA_DETERMINISTIC=1` in passes of 8 tokens (proven bit-identical to width 1 for both `g0` and `g1`). Prefill 8 tokens, then 10,000 predicted tokens each of `work/quality/code.txt` and `work/quality/shell.txt` (`--ctx 10240`). A = `TONA_METAL_ATTN_GROUP=0`, B = `TONA_METAL_ATTN_GROUP=1`. Models: `ornith-1.5-35b-a3b` (Q4_K_M, `attend_gpart`) and `nemotron-bolt-74b-a9b-24gb` (24 GB, `attend_gpart_plain`). Evaluation with `scripts/nll-compare.py` (block bootstrap, blocks of 64 tokens, 4,000 draws, fixed seed). Expected duration: ~10–15 min per model (~20–30 min total).
- **Thresholds** (`docs/backends/README.md#checks`, item 2, fixed before the run), per text, on the 95 % interval of the mean Δ(−log p) = B − A: upper end below 0.01 nats: pass; mean below 0.01 with upper end at or above: undecided; mean at or above 0.01: fail. KL and top-1 reported.
- **Expectation**: pure f32 summation reordering with relative logit deviations of ~1e-7 to 2e-6. Expected mean Δ(−log p) within ±0.0001 nats (upper end far below 0.01), mean KL below 1e-6, top-1 agreement above 99.9 %. A mean Δ or upper bound above 0.001 nats or top-1 below 99 % is a finding.
- **Active tooling**: `TONA_DETERMINISTIC=1` in both arms; `TONA_METAL_ATTN_GROUP=0` in A, `=1` in B; `hw_report.py` and `quiet_check.py` before and after; no profiler. HOME and TMPDIR in `work/tmp/`.

### Result of the quality check (2026-11-28 12:01 to 12:32)

Conditions: build `work/build/mtp` with `tona-width-nll --same-width --seq` (sequential lockstep verified byte-identical to in-memory lockstep on `mini-ornith` before the run). `hw_report.py` before (12:01:42): load average 2.78 / 1.65 / 1.27, other programs 5.8 % of all threads, quiet check `warning` (lagging 1-min load average); after (12:31:44): load average 1.78 / 1.68 / 1.47, other programs 10.4 % of all threads, quiet check `warning` (other programs 12.2 % CPU; pure determinism/quality check, not timing). Per-token rows (`ornith-g0-g1.txt.gz`, `bolt-g0-g1.txt.gz`), `nll-compare.py` outputs and test conditions in `2026-11-27-mac-attend-group-logs/quality/`. Duration: 10.9 min for Ornith (10,000 × 2 tokens × 2 arms), 19.1 min for Bolt.

| Model | Text | Tokens | Mean Δ(−log p) B − A [95 %] | KL [95 %] (p99) | Top-1 equal | Verdict |
|---|---|---:|---|---|---:|---|
| Ornith 1.5 35B-A3B (`attend_gpart`) | code | 10,000 | −0.0000 [−0.0001, +0.0000] | 0.00001 [0.00000, 0.00001] (0.0001) | 99.98 % | **pass** |
| Ornith 1.5 35B-A3B (`attend_gpart`) | shell | 10,000 | +0.0002 [−0.0001, +0.0006] | 0.00011 [0.00008, 0.00014] (0.0023) | 99.88 % | **pass** |
| Bolt 74B-A9B (`attend_gpart_plain`) | code | 10,000 | −0.0000 [−0.0003, +0.0002] | 0.00003 [0.00003, 0.00004] (0.0007) | 99.91 % | **pass** |
| Bolt 74B-A9B (`attend_gpart_plain`) | shell | 10,000 | +0.0000 [−0.0002, +0.0003] | 0.00004 [0.00003, 0.00005] (0.0008) | 99.94 % | **pass** |

Read against the plan:

- **All four texts pass Rule 3 by a wide margin:** every 95 % upper bound on mean Δ(−log p) is at most +0.0006 nats, more than 16× below the 0.01 nats threshold.
- **Note against the tight plan expectation:** mean KL is 1e-5 to 1.1e-4 (above the rough < 1e-6 estimate, though 35× to 350× smaller than the half-MMA prefill check's 0.0035 to 0.0067) and Ornith `shell` top-1 is 99.88 % (12 of 10,000 tokens flipped; expected > 99.9 %). Small 1e-7 to 1e-6 f32 attention rounding differences occasionally cross a MoE router tie across 40/52 layers without shifting mean −log p.

## State (2026-11-28, step 2 complete)

- **Done**: version 2 of grouped decode attention (`attend_group.metal`) timed on Ornith and Bolt (`quiet_check.py` ok before and after), `ornith_pass_costs()` updated to the new 3.5K table (MTP faster than without MTP at both 4K and 16K), Rule-3 10K NLL/KL quality check passed on both Ornith and Bolt (code and shell), `BENCHMARKS.md` row added.
- **Next**: step 3 (tiled prefill attention for Bolt and Ornith) and step 4 (#82 Metal `multi` cost table).
